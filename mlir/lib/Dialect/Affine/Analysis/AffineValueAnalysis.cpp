//===- AffineValueAnalysis.cpp - SSA value definition analysis ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements AffineValueAnalysis, an SSA-value-centered constraint
// and piecewise min/max definition analysis built on FlatAffineValueConstraints
// and PresburgerSet/PresburgerRelation.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/Analysis/AffineValueAnalysis.h"
#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Analysis/Presburger/PresburgerRelation.h"
#include "mlir/Analysis/Presburger/PresburgerSpace.h"
#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IntegerSet.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include <algorithm>
#include <cassert>
#include <iterator>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::affine;
using namespace mlir::presburger;

namespace {
/// Maximum traversal depth for nested value definitions in single-polyhedron
/// loop domain construction.
constexpr unsigned kMaxSinglePolyTraversalDepth = 16;

/// Maximum temporary min/max definitions collected for a single loop op before
/// polarity elimination.
constexpr unsigned kMaxLoopBoundMinMaxDefs = 128;

/// Limit the search for one branch covering the entire loop domain.
constexpr unsigned kMaxSinglePolyNodes = 64;

/// Maximum number of new inequalities budgeted for Fourier-Motzkin
/// projection across all min/max definitions of a single loop op.
constexpr unsigned kMaxProjectionBudget = 1024;
} // namespace

/// Composes affine.apply definitions into `map` and `operands`, then
/// simplifies and canonicalizes the result.
static void composeAndSimplifyAffineMap(AffineMap &map,
                                        SmallVectorImpl<Value> &operands) {
  fullyComposeAffineMapAndOperands(&map, &operands);
  map = simplifyAffineMap(map);
  canonicalizeMapAndOperands(&map, &operands);
}

/// Appends a valid symbol `val` (and its constant equality if known) to `cst`.
static LogicalResult addValidSymbolToCst(FlatAffineValueConstraints &cst,
                                         Value val) {
  if (cst.containsVar(val))
    return success();
  if (!isValidSymbol(val))
    return failure();
  cst.appendSymbolVar(val);
  if (std::optional<int64_t> cstVal = getConstantIntValue(val))
    cst.addBound(BoundType::EQ, val, *cstVal);
  return success();
}

/// Verifies loop IV preconditions and delegates constraint construction for
/// `op` to FlatAffineValueConstraints.
static LogicalResult addRawLoopDomain(FlatAffineValueConstraints &cst,
                                      Operation *op) {
  if (AffineForOp forOp = dyn_cast_or_null<AffineForOp>(op)) {
    if (!cst.containsVar(forOp.getInductionVar()))
      return failure();
    return cst.addAffineForOpDomain(forOp);
  }
  if (AffineParallelOp parallelOp = dyn_cast_or_null<AffineParallelOp>(op)) {
    if (!llvm::all_of(parallelOp.getIVs(),
                      [&](Value iv) { return cst.containsVar(iv); }))
      return failure();
    return cst.addAffineParallelOpDomain(parallelOp);
  }
  return failure();
}

bool AffineValueAnalysis::MinMaxDef::isMax() const {
  return isa<AffineMaxOp>(value.getDefiningOp());
}

LogicalResult AffineValueAnalysis::collectValueDefs(
    FlatAffineValueConstraints &cst, Value val,
    SmallVectorImpl<MinMaxDef> &defs, unsigned maxDefs, unsigned maxDepth,
    unsigned depth, bool allowOuterLoopIVs) {
  if (!val)
    return failure();
  if (depth > maxDepth)
    return failure();
  if (cst.containsVar(val))
    return success();

  Operation *defOp = val.getDefiningOp();
  if (AffineApplyOp applyOp = dyn_cast_or_null<AffineApplyOp>(defOp)) {
    AffineMap map = applyOp.getAffineMap();
    SmallVector<Value> operands(applyOp.getOperands());
    composeAndSimplifyAffineMap(map, operands);
    for (Value operand : operands) {
      if (failed(collectValueDefs(cst, operand, defs, maxDefs, maxDepth,
                                  depth + 1, allowOuterLoopIVs)))
        return failure();
    }
    return success();
  }

  if (isa_and_nonnull<AffineMinOp, AffineMaxOp>(defOp) && !isValidSymbol(val)) {
    AffineMap map = isa<AffineMinOp>(defOp)
                        ? cast<AffineMinOp>(defOp).getAffineMap()
                        : cast<AffineMaxOp>(defOp).getAffineMap();
    SmallVector<Value> operands(defOp->getOperands());
    composeAndSimplifyAffineMap(map, operands);
    if (map.getNumResults() == 0)
      return failure();

    for (Value operand : operands) {
      if (failed(collectValueDefs(cst, operand, defs, maxDefs, maxDepth,
                                  depth + 1, allowOuterLoopIVs)))
        return failure();
    }

    if (defs.size() >= maxDefs)
      return failure();

    // Locals cannot carry SSA identifiers. Use a temporary dimension while
    // building constraints, then eliminate it or convert it to a local.
    cst.appendDimVar(val);
    defs.push_back(MinMaxDef{val, map, std::move(operands)});
    return success();
  }

  // A loop bound may reference an outer IV missing from the domain.
  // Recursively add the outer loop's bounds unless the caller has already
  // registered the IV, for example to keep a tile IV free.
  if (allowOuterLoopIVs) {
    if (AffineForOp outerFor = getForInductionVarOwner(val)) {
      cst.appendDimVar(val);
      return addAffineLoopDomain(cst, outerFor);
    }
    if (AffineParallelOp outerPar = getAffineParallelInductionVarOwner(val)) {
      cst.appendDimVar(outerPar.getIVs());
      return addAffineLoopDomain(cst, outerPar);
    }
  }

  // Any remaining value must be a valid affine symbol. If its value is
  // constant, also record the equality that fixes it to that constant.
  return addValidSymbolToCst(cst, val);
}

LogicalResult AffineValueAnalysis::collectLoopBoundDefs(
    FlatAffineValueConstraints &cst, Operation *op,
    SmallVectorImpl<MinMaxDef> &defs, unsigned maxDefs, unsigned maxDepth,
    bool allowOuterLoopIVs) {
  auto collectMap = [&](AffineMap map, ValueRange operands) -> LogicalResult {
    if (map.isSingleConstant())
      return success();
    SmallVector<Value> composedOperands(operands.begin(), operands.end());
    composeAndSimplifyAffineMap(map, composedOperands);
    for (Value operand : composedOperands) {
      if (failed(collectValueDefs(cst, operand, defs, maxDefs, maxDepth,
                                  /*depth=*/0, allowOuterLoopIVs)))
        return failure();
    }
    return success();
  };

  if (AffineForOp forOp = dyn_cast_or_null<AffineForOp>(op)) {
    if (!forOp.hasConstantLowerBound() &&
        failed(collectMap(forOp.getLowerBoundMap(),
                          forOp.getLowerBoundOperands())))
      return failure();
    if (!forOp.hasConstantUpperBound() &&
        failed(collectMap(forOp.getUpperBoundMap(),
                          forOp.getUpperBoundOperands())))
      return failure();
    return success();
  }

  if (AffineParallelOp parallelOp = dyn_cast_or_null<AffineParallelOp>(op)) {
    for (unsigned i = 0, e = parallelOp.getNumDims(); i < e; ++i) {
      if (failed(collectMap(parallelOp.getLowerBoundMap(i),
                            parallelOp.getLowerBoundsOperands())) ||
          failed(collectMap(parallelOp.getUpperBoundMap(i),
                            parallelOp.getUpperBoundsOperands())))
        return failure();
    }
    return success();
  }

  return failure();
}

namespace {
/// How a temporary dimension is constrained before adding its definition.
struct VariableBounds {
  VariableBounds(const IntegerRelation &cst, unsigned pos) {
    hasEquality =
        cst.findConstraintWithNonZeroAt(pos, /*isEq=*/true).has_value();

    // TODO: Consider exposing IntegerRelation::getNumLowerAndUpperBounds(pos)
    // to share this count with getBestVarToEliminate.
    for (unsigned row = 0, end = cst.getNumInequalities(); row < end; ++row) {
      const DynamicAPInt &coeff = cst.atIneq(row, pos);
      if (coeff > 0)
        ++lowerBounds;
      else if (coeff < 0)
        ++upperBounds;
    }
  }

  /// Count the inequalities that bound the variable from either side.
  unsigned numBounds() const { return lowerBounds + upperBounds; }

  bool empty() const { return !hasEquality && numBounds() == 0; }

  /// Check whether relaxing the definition of x preserves the projection
  /// onto the remaining variables.
  ///
  /// For x = max(a, b), the relaxation adds lower bounds x >= a and x >= b.
  /// Lowering x to max(a, b) preserves all pre-existing upper bounds.
  /// For x = min(a, b), the relaxation adds upper bounds x <= a and x <= b.
  /// Raising x to min(a, b) preserves all pre-existing lower bounds.
  bool canRelax(bool isMax) const {
    if (hasEquality)
      return false;

    return isMax ? lowerBounds == 0 : upperBounds == 0;
  }

  /// Whether any equality has a nonzero coefficient on the temporary x.
  bool hasEquality;

  /// Number of inequalities a*x + b >= 0 with a > 0, which bound x from below.
  unsigned lowerBounds = 0;

  /// Number of inequalities a*x + b >= 0 with a < 0, which bound x from above.
  unsigned upperBounds = 0;
};
} // namespace

/// Visit users before their operands so each projection exposes the next
/// set of bounds. Keep definitions that still require branch expansion.
LogicalResult AffineValueAnalysis::eliminateConvexDefsByPolarity(
    FlatAffineValueConstraints &cst, SmallVectorImpl<MinMaxDef> &defs) {
  if (defs.empty())
    return success();

  unsigned remainingProjectionBudget = kMaxProjectionBudget;

  // A value stays live if a min/max definition retained for branch expansion
  // needs it, even when no constraint in cst references it.
  llvm::SmallDenseSet<Value> liveValues;
  auto markOperandsLive = [&](const MinMaxDef &def) {
    liveValues.insert(def.operands.begin(), def.operands.end());
  };

  for (const MinMaxDef &def : llvm::reverse(defs)) {
    if (liveValues.contains(def.value)) {
      markOperandsLive(def);
      continue;
    }

    unsigned pos = 0;
    if (!cst.findVar(def.value, &pos))
      return failure();

    VariableBounds bounds(cst, pos);
    if (bounds.empty()) {
      cst.removeVar(pos);
      continue;
    }

    // A single candidate fixes the result exactly, regardless of its uses.
    BoundType type = BoundType::EQ;
    unsigned numCandidates = def.map.getNumResults();
    if (numCandidates > 1) {
      bool isMax = def.isMax();
      if (!bounds.canRelax(isMax)) {
        markOperandsLive(def);
        continue;
      }

      // Fourier-Motzkin pairs each existing bound with every candidate.
      unsigned numBounds = bounds.numBounds();
      if (numBounds > remainingProjectionBudget / numCandidates) {
        markOperandsLive(def);
        continue;
      }
      remainingProjectionBudget -= numBounds * numCandidates;
      type = isMax ? BoundType::LB : BoundType::UB;
    }

    // The new bounds have unit coefficients on the result, so projection
    // preserves exactly the integer solutions.
    AffineMap map = cst.computeAlignedMap(def.map, def.operands);
    if (failed(cst.addBound(type, pos, map, /*isClosedBound=*/true)))
      return failure();
    cst.projectOut(pos);
  }

  // Only the remaining dimensions need definitions for branch expansion.
  ArrayRef<Identifier> remainingDims = cst.getIds(VarKind::SetDim);
  llvm::erase_if(defs, [&](const MinMaxDef &def) {
    return !llvm::is_contained(remainingDims, Identifier(def.value));
  });
  return success();
}

LogicalResult AffineValueAnalysis::expandMinMaxDefs(
    const FlatAffineValueConstraints &constraints, ArrayRef<MinMaxDef> defs,
    const Options *piecewiseOptions, unsigned &visitedNodes,
    SmallVectorImpl<FlatAffineValueConstraints> &branches) {
  if (defs.empty()) {
    // Count only complete, non-empty branches against the output limit.
    // Dropping a branch would omit valid integer points.
    if (piecewiseOptions && branches.size() >= piecewiseOptions->maxBranches)
      return failure();
    branches.push_back(constraints);
    return success();
  }

  const MinMaxDef &def = defs.front();
  unsigned resultPos = 0;
  if (!constraints.findVar(def.value, &resultPos))
    return failure();
  AffineMap alignedMap = constraints.computeAlignedMap(def.map, def.operands);
  BoundType boundType = def.isMax() ? BoundType::LB : BoundType::UB;
  unsigned maxNodes =
      piecewiseOptions ? piecewiseOptions->maxNodes : kMaxSinglePolyNodes;

  // A covering branch must include ties. For example, the branch x = i
  // covers x = max(1, i) for all i >= 1 only if it includes i = 1.
  bool allowTiesWithEarlierCandidates = !piecewiseOptions;

  // Disjoint branches for x = max(a, b, c). Reverse the inequalities for min.
  //
  //   Branch 0    x = a    x >= b   x >= c
  //   Branch 1    x > a    x = b    x >= c
  //   Branch 2    x > a    x > b    x = c
  for (unsigned candidate = 0, numCandidates = alignedMap.getNumResults();
       candidate < numCandidates; ++candidate) {
    // Every attempted candidate consumes a node, even if it is infeasible.
    if (visitedNodes >= maxNodes)
      return failure();
    ++visitedNodes;

    FlatAffineValueConstraints branch = constraints;

    // For disjoint branches, earlier candidates win ties.
    if (candidate > 0) {
      AffineMap earlier = alignedMap.getSliceMap(0, candidate);
      if (failed(branch.addBound(boundType, resultPos, earlier,
                                 allowTiesWithEarlierCandidates)))
        return failure();
    }

    // Set the result equal to the selected candidate.
    AffineMap selected = alignedMap.getSliceMap(candidate, 1);
    if (failed(branch.addBound(BoundType::EQ, resultPos, selected,
                               /*isClosedBound=*/true)))
      return failure();

    // Both modes allow ties with later candidates.
    if (candidate + 1 < numCandidates) {
      AffineMap later =
          alignedMap.getSliceMap(candidate + 1, numCandidates - candidate - 1);
      if (failed(branch.addBound(boundType, resultPos, later,
                                 /*isClosedBound=*/true)))
        return failure();
    }

    if (branch.isIntegerEmpty())
      continue;

    if (failed(expandMinMaxDefs(branch, defs.drop_front(), piecewiseOptions,
                                visitedNodes, branches)))
      return failure();
  }
  return success();
}

/// Find a branch that contains the union, allowing candidates to tie at
/// different points. For 1 <= i <= 5, max(1, 2*i - 5, i) has two singleton
/// branches at opposite ends before the branch covering the entire interval.
static FlatAffineValueConstraints *
findCoveringBranch(MutableArrayRef<FlatAffineValueConstraints> branches) {
  assert(!branches.empty());
  if (branches.size() == 1)
    return &branches.front();

  // Avoid general Presburger subtraction with existential variables.
  for (const FlatAffineValueConstraints &branch : branches)
    if (branch.getNumLocalVars())
      return nullptr;

  // A branch missing any point cannot be the cover. Check the surviving
  // candidate against all earlier branches in a second linear pass.
  FlatAffineValueConstraints *cover = &branches.front();
  for (FlatAffineValueConstraints &branch : branches.drop_front())
    if (!branch.isSubsetOf(*cover))
      cover = &branch;
  for (const FlatAffineValueConstraints &branch : branches) {
    if (&branch == cover)
      break;
    if (!branch.isSubsetOf(*cover))
      return nullptr;
  }
  return cover;
}

LogicalResult
mlir::affine::addAffineLoopDomain(FlatAffineValueConstraints &domain,
                                  Operation *op) {
  FlatAffineValueConstraints candidate = domain;
  SmallVector<AffineValueAnalysis::MinMaxDef, 4> newDefs;
  if (failed(AffineValueAnalysis::collectLoopBoundDefs(
          candidate, op, newDefs, kMaxLoopBoundMinMaxDefs,
          kMaxSinglePolyTraversalDepth, /*allowOuterLoopIVs=*/true)))
    return failure();

  if (failed(addRawLoopDomain(candidate, op)))
    return failure();

  if (failed(AffineValueAnalysis::eliminateConvexDefsByPolarity(candidate,
                                                                newDefs)))
    return failure();

  if (!newDefs.empty()) {
    // For the flat API, one branch must cover the full domain.
    SmallVector<FlatAffineValueConstraints, 1> branches;
    unsigned visitedNodes = 0;
    if (failed(AffineValueAnalysis::expandMinMaxDefs(
            candidate, newDefs, /*piecewiseOptions=*/nullptr, visitedNodes,
            branches)))
      return failure();

    if (branches.empty()) {
      // Retain the original dimensions and symbols in an empty domain.
      candidate.clearConstraints();
      candidate.removeVarRange(VarKind::Local, 0, candidate.getNumLocalVars());
      SmallVector<int64_t, 8> unsat(candidate.getNumCols(), 0);
      unsat.back() = -1;
      candidate.addInequality(unsat);
    } else {
      FlatAffineValueConstraints *cover = findCoveringBranch(branches);
      if (!cover)
        return failure();
      candidate = std::move(*cover);
    }

    // Each temporary is either unconstrained or fixed by a unit equality.
    for (const AffineValueAnalysis::MinMaxDef &def : llvm::reverse(newDefs)) {
      unsigned pos = 0;
      if (!candidate.findVar(def.value, &pos))
        return failure();
      candidate.projectOut(pos);
    }
    candidate.removeRedundantConstraints();
  }

  domain = std::move(candidate);
  return success();
}

LogicalResult
mlir::affine::addAffineIfDomain(FlatAffineValueConstraints &domain,
                                AffineIfOp ifOp) {
  IntegerSet set = ifOp.getIntegerSet();
  SmallVector<Value> operands(ifOp.getOperands());

  // Keep each constraint paired with its equality flag while composing applies.
  if (llvm::any_of(operands, [](Value v) {
        return v.getDefiningOp<AffineApplyOp>() != nullptr;
      })) {
    AffineMap map = AffineMap::get(set.getNumDims(), set.getNumSymbols(),
                                   set.getConstraints(), set.getContext());
    fullyComposeAffineMapAndOperands(&map, &operands);
    map = simplifyAffineMap(map);
    set = IntegerSet::get(map.getNumDims(), map.getNumSymbols(),
                          map.getResults(), set.getEqFlags());
  }
  canonicalizeSetAndOperands(&set, &operands);

  // Only the piecewise path registers min/max results as temporary dimensions.
  // Adding an unregistered result here would invent an independent loop IV.
  for (Value dim : ArrayRef<Value>(operands).take_front(set.getNumDims())) {
    if (!domain.containsVar(dim) && !isAffineInductionVar(dim))
      return failure();
  }

  FailureOr<FlatAffineValueConstraints> cst =
      FlatAffineValueConstraints::create(set, operands);
  if (failed(cst))
    return failure();

  domain.mergeAndAlignVarsWithOther(0, &*cst);
  domain.append(*cst);
  return success();
}

AffineValueAnalysis::AffineValueAnalysis(
    const FlatAffineValueConstraints &domain, Options options)
    : baseCst(domain), options(options) {
  // Value registration uses IDs to look up SSA values. Only enable IDs when
  // needed because resetIds() clears existing IV and symbol bindings.
  if (!baseCst.getSpace().isUsingIds())
    baseCst.resetIds();
}

FailureOr<AffineValueAnalysis>
AffineValueAnalysis::createForOps(ArrayRef<Operation *> ops,
                                  Operation *accessOp, Options options) {
  SmallVector<Value> indices;
  extractInductionVars(ops, indices);
  FlatAffineValueConstraints initCst(indices.size(), /*numSymbols=*/0,
                                     /*numLocals=*/0, indices);
  AffineValueAnalysis analysis(initCst, options);
  for (Operation *op : ops)
    if (failed(analysis.addAffineOpDomain(op, accessOp)))
      return failure();
  return analysis;
}

LogicalResult AffineValueAnalysis::registerValues(ValueRange values) {
  // Registration only appends variables, constraints and definitions.
  IntegerRelation::CountsSnapshot counts = baseCst.getCounts();
  size_t numDefs = minMaxDefs.size();
  for (Value val : values) {
    if (failed(collectValueDefs(baseCst, val, minMaxDefs, options.maxMinMaxOps,
                                options.maxTraversalDepth, /*depth=*/0,
                                /*allowOuterLoopIVs=*/false))) {
      baseCst.truncate(counts);
      minMaxDefs.truncate(numDefs);
      return failure();
    }
  }
  if (minMaxDefs.size() > numDefs)
    sawMinMaxDef = true;
  return success();
}

LogicalResult AffineValueAnalysis::addAffineLoopOpDomain(Operation *op) {
  if (AffineForOp forOp = dyn_cast<AffineForOp>(op)) {
    if (forOp.getStepAsInt() != 1)
      return failure();
  } else if (AffineParallelOp parallelOp = dyn_cast<AffineParallelOp>(op)) {
    if (!llvm::all_of(parallelOp.getSteps(),
                      [](int64_t step) { return step == 1; }))
      return failure();
  } else {
    return failure();
  }

  SmallVector<MinMaxDef, 4> newDefs;
  unsigned maxLoopDefs =
      std::max(kMaxLoopBoundMinMaxDefs, options.maxMinMaxOps);

  // createForOps already registered all enclosing IVs as dimensions, so
  // there is no need to collect outer loop bounds recursively.
  if (failed(collectLoopBoundDefs(baseCst, op, newDefs, maxLoopDefs,
                                  options.maxTraversalDepth,
                                  /*allowOuterLoopIVs=*/false)))
    return failure();

  // With min/max results registered as temporary dimensions, the standard
  // loop domain builder can use them directly in the bound constraints.
  if (failed(addRawLoopDomain(baseCst, op)))
    return failure();

  if (!newDefs.empty())
    sawMinMaxDef = true;

  // Eliminate convex loop bounds before charging the piecewise min/max budget.
  if (failed(eliminateConvexDefsByPolarity(baseCst, newDefs)))
    return failure();

  if (minMaxDefs.size() + newDefs.size() > options.maxMinMaxOps)
    return failure();

  minMaxDefs.append(newDefs.begin(), newDefs.end());
  return success();
}

LogicalResult AffineValueAnalysis::addAffineIfOpDomain(AffineIfOp ifOp) {
  if (succeeded(addAffineIfDomain(baseCst, ifOp)))
    return success();
  if (failed(registerValues(ifOp.getOperands())))
    return failure();
  return addAffineIfDomain(baseCst, ifOp);
}

LogicalResult AffineValueAnalysis::addAffineOpDomain(Operation *op,
                                                     Operation *accessOp) {
  if (isa<AffineForOp, AffineParallelOp>(op))
    return addAffineLoopOpDomain(op);
  if (AffineIfOp ifOp = dyn_cast<AffineIfOp>(op)) {
    // The integer set describes only the then branch.
    if (accessOp &&
        ifOp.getElseRegion().isAncestor(accessOp->getParentRegion()))
      return failure();
    return addAffineIfOpDomain(ifOp);
  }
  return failure();
}

/// Hide temporary min/max dimensions after adding all constraints on them.
void AffineValueAnalysis::convertTempVarsToLocals(IntegerRelation &rel) const {
  for (const MinMaxDef &def : minMaxDefs) {
    Identifier id(def.value);
    ArrayRef<Identifier> ids = rel.getIds(VarKind::SetDim);
    const Identifier *it = llvm::find(ids, id);
    if (it != ids.end()) {
      unsigned pos = std::distance(ids.begin(), it);
      rel.convertToLocal(VarKind::SetDim, pos, pos + 1);
    }
  }
}

/// Preserve IV and symbol identifiers even when no branch survives.
PresburgerSpace AffineValueAnalysis::getVisibleDomainSpace() const {
  IntegerPolyhedron visible(baseCst.getSpace());
  convertTempVarsToLocals(visible);
  return visible.getSpace().getSpaceWithoutLocals();
}

LogicalResult AffineValueAnalysis::expand(
    SmallVectorImpl<FlatAffineValueConstraints> &branches) const {
  if (baseCst.isIntegerEmpty())
    return success();
  unsigned visitedNodes = 0;
  return expandMinMaxDefs(baseCst, minMaxDefs, &options, visitedNodes,
                          branches);
}

LogicalResult AffineValueAnalysis::buildDomainSet(PresburgerSet &domain) const {
  SmallVector<FlatAffineValueConstraints, 1> branches;
  if (failed(expand(branches)))
    return failure();

  // Expansion preserves the dimension and symbol order in every branch.
  domain = PresburgerSet::getEmpty(getVisibleDomainSpace());
  for (FlatAffineValueConstraints &branch : branches) {
    convertTempVarsToLocals(branch);
    domain.unionInPlace(branch);
  }
  return success();
}

LogicalResult
AffineValueAnalysis::buildAccessRelation(const AffineValueMap &accessValueMap,
                                         PresburgerRelation &rel) {
  AffineMap composedMap = accessValueMap.getAffineMap();
  SmallVector<Value> composedOperands(accessValueMap.getOperands());
  composeAndSimplifyAffineMap(composedMap, composedOperands);

  if (failed(registerValues(composedOperands)))
    return failure();

  // Alignment requires a column for every remaining operand.
  for (Value operand : composedOperands)
    if (!baseCst.containsVar(operand))
      return failure();

  SmallVector<FlatAffineValueConstraints, 1> branches;
  if (failed(expand(branches)))
    return failure();

  // Flatten the access map once. An empty domain needs only the result rank.
  IntegerRelation access(PresburgerSpace::getSetSpace());
  if (!branches.empty()) {
    AffineMap alignedMap =
        baseCst.computeAlignedMap(composedMap, composedOperands);
    if (failed(getRelationFromMap(alignedMap, access)))
      return failure();
  }

  PresburgerSpace space = getVisibleDomainSpace();
  unsigned numInputs = space.getNumSetDimVars();
  unsigned numResults = composedMap.getNumResults();
  space.convertVarKind(VarKind::SetDim, 0, numInputs, VarKind::Domain, 0);
  space.insertVar(VarKind::Range, 0, numResults);
  rel = PresburgerRelation::getEmpty(space);

  // Match the access columns [IVs, temporaries, results] before intersecting.
  // Only the IVs remain in the domain after hiding the temporaries.
  for (IntegerRelation &branch : branches) {
    branch.appendVar(VarKind::SetDim, numResults);
    IntegerRelation piece = branch.intersect(access);
    convertTempVarsToLocals(piece);
    piece.convertVarKind(VarKind::SetDim, 0, numInputs, VarKind::Domain);
    rel.unionInPlace(piece);
  }
  return success();
}

LogicalResult
AffineValueAnalysis::getValueRelation(Value value,
                                      PresburgerRelation &rel) const {
  if (!value)
    return failure();
  AffineMap idMap =
      AffineMap::getMultiDimIdentityMap(/*numDims=*/1, value.getContext());
  AffineValueMap valueMap(idMap, ArrayRef<Value>(value));
  AffineValueAnalysis query = *this;
  return query.buildAccessRelation(valueMap, rel);
}
