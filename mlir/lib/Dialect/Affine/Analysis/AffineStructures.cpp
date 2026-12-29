//===- AffineStructures.cpp - MLIR Affine Structures Class-----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Structures for affine/polyhedral analysis of affine dialect ops.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Analysis/Presburger/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>

#define DEBUG_TYPE "affine-structures"

using namespace mlir;
using namespace affine;
using namespace presburger;

FailureOr<FlatAffineValueConstraints>
FlatAffineValueConstraints::create(IntegerSet set, ValueRange operands) {
  bool error = false;
  FlatAffineValueConstraints cst(set, operands, &error);
  if (error)
    return failure();
  return cst;
}

LogicalResult
FlatAffineValueConstraints::addInductionVarOrTerminalSymbol(Value val) {
  if (containsVar(val))
    return success();

  // Caller is expected to fully compose map/operands if necessary.
  if (val.getDefiningOp<affine::AffineApplyOp>() ||
      (!isValidSymbol(val) && !isAffineInductionVar(val))) {
    LLVM_DEBUG(llvm::dbgs()
               << "only valid terminal symbols and affine IVs supported\n");
    return failure();
  }
  // Outer loop IVs could be used in forOp's bounds.
  if (auto loop = getForInductionVarOwner(val)) {
    appendDimVar(val);
    if (failed(this->addAffineForOpDomain(loop))) {
      LLVM_DEBUG(
          loop.emitWarning("failed to add domain info to constraint system"));
      return failure();
    }
    return success();
  }

  if (auto parallel = getAffineParallelInductionVarOwner(val)) {
    appendDimVar(parallel.getIVs());
    if (failed(this->addAffineParallelOpDomain(parallel))) {
      LLVM_DEBUG(parallel.emitWarning(
          "failed to add domain info to constraint system"));
      return failure();
    }
    return success();
  }

  // Add top level symbol.
  appendSymbolVar(val);
  // Check if the symbol is a constant.
  if (std::optional<int64_t> constOp = getConstantIntValue(val))
    addBound(BoundType::EQ, val, constOp.value());
  return success();
}

/// Add a bound and report whether it required min/max expansion.
static LogicalResult addBoundImpl(FlatAffineValueConstraints &cst,
                                  BoundType type, unsigned &pos,
                                  AffineMap boundMap, ValueRange boundOperands,
                                  bool *usedMinMax = nullptr);

/// Adds a lower/upper bound pair for `pos`. If a lower bound that expands
/// affine.min/max fails, retries by adding the upper bound first on a clean
/// copy so disjunctive lower bounds can leverage the upper bound.
static LogicalResult addBoundPair(FlatAffineValueConstraints &cst, unsigned pos,
                                  AffineMap lbMap, ValueRange lbOperands,
                                  AffineMap ubMap, ValueRange ubOperands) {
  auto addOne = [](FlatAffineValueConstraints &target, BoundType type,
                   unsigned &targetPos, AffineMap map, ValueRange operands,
                   bool *usedMinMax = nullptr) -> LogicalResult {
    if (map.isSingleConstant()) {
      int64_t val = map.getSingleConstantResult();
      target.addBound(type, targetPos, type == BoundType::UB ? val - 1 : val);
      return success();
    }
    return addBoundImpl(target, type, targetPos, map, operands, usedMinMax);
  };

  unsigned curPos = pos;
  bool lbUsedMinMax = false;
  if (succeeded(
          addOne(cst, BoundType::LB, curPos, lbMap, lbOperands, &lbUsedMinMax)))
    return addOne(cst, BoundType::UB, curPos, ubMap, ubOperands);

  // Only retry when LB failed inside min/max expansion, where `cst` is clean.
  if (!lbUsedMinMax)
    return failure();

  FlatAffineValueConstraints retry = cst;
  curPos = pos;
  if (failed(addOne(retry, BoundType::UB, curPos, ubMap, ubOperands)))
    return failure();
  if (failed(addOne(retry, BoundType::LB, curPos, lbMap, lbOperands)))
    return failure();
  cst = std::move(retry);
  return success();
}

LogicalResult
FlatAffineValueConstraints::addAffineForOpDomain(AffineForOp forOp) {
  unsigned pos;
  // Pre-condition for this method.
  if (!findVar(forOp.getInductionVar(), &pos)) {
    assert(false && "Value not found");
    return failure();
  }

  int64_t step = forOp.getStepAsInt();
  if (step != 1) {
    if (!forOp.hasConstantLowerBound())
      LLVM_DEBUG(forOp.emitWarning("domain conservatively approximated"));
    else {
      // Add constraints for the stride.
      // (iv - lb) % step = 0 can be written as:
      // (iv - lb) - step * q = 0 where q = (iv - lb) / step.
      // Add local variable 'q' and add the above equality.
      // The first constraint is q = (iv - lb) floordiv step
      SmallVector<int64_t, 8> dividend(getNumCols(), 0);
      int64_t lb = forOp.getConstantLowerBound();
      dividend[pos] = 1;
      dividend.back() -= lb;
      unsigned qPos = addLocalFloorDiv(dividend, step);
      // Second constraint: (iv - lb) - step * q = 0.
      SmallVector<int64_t, 8> eq(getNumCols(), 0);
      eq[pos] = 1;
      eq.back() -= lb;
      // For the local var just added above.
      eq[qPos] = -step;
      addEquality(eq);
    }
  }

  return addBoundPair(*this, pos, forOp.getLowerBoundMap(),
                      forOp.getLowerBoundOperands(), forOp.getUpperBoundMap(),
                      forOp.getUpperBoundOperands());
}

LogicalResult FlatAffineValueConstraints::addAffineParallelOpDomain(
    AffineParallelOp parallelOp) {
  size_t ivPos = 0;
  for (Value iv : parallelOp.getIVs()) {
    unsigned pos;
    if (!findVar(iv, &pos)) {
      assert(false && "variable expected for the IV value");
      return failure();
    }
    if (failed(addBoundPair(*this, pos, parallelOp.getLowerBoundMap(ivPos),
                            parallelOp.getLowerBoundsOperands(),
                            parallelOp.getUpperBoundMap(ivPos),
                            parallelOp.getUpperBoundsOperands())))
      return failure();
    ++ivPos;
  }
  return success();
}

LogicalResult
FlatAffineValueConstraints::addDomainFromSliceMaps(ArrayRef<AffineMap> lbMaps,
                                                   ArrayRef<AffineMap> ubMaps,
                                                   ArrayRef<Value> operands) {
  assert(lbMaps.size() == ubMaps.size());
  assert(lbMaps.size() <= getNumDimVars());

  for (unsigned i = 0, e = lbMaps.size(); i < e; ++i) {
    AffineMap lbMap = lbMaps[i];
    AffineMap ubMap = ubMaps[i];
    assert(!lbMap || lbMap.getNumInputs() == operands.size());
    assert(!ubMap || ubMap.getNumInputs() == operands.size());

    // Check if this slice is just an equality along this dimension. If so,
    // retrieve the existing loop it equates to and add it to the system.
    if (lbMap && ubMap && lbMap.getNumResults() == 1 &&
        ubMap.getNumResults() == 1 &&
        lbMap.getResult(0) + 1 == ubMap.getResult(0) &&
        // The condition above will be true for maps describing a single
        // iteration (e.g., lbMap.getResult(0) = 0, ubMap.getResult(0) = 1).
        // Make sure we skip those cases by checking that the lb result is not
        // just a constant.
        !isa<AffineConstantExpr>(lbMap.getResult(0))) {
      // Limited support: we expect the lb result to be just a loop dimension.
      // Not supported otherwise for now.
      AffineDimExpr result = dyn_cast<AffineDimExpr>(lbMap.getResult(0));
      if (!result)
        return failure();

      AffineForOp loop =
          getForInductionVarOwner(operands[result.getPosition()]);
      if (!loop)
        return failure();

      if (failed(addAffineForOpDomain(loop)))
        return failure();
      continue;
    }

    // This slice refers to a loop that doesn't exist in the IR yet. Add its
    // bounds to the system assuming its dimension variable position is the
    // same as the position of the loop in the loop nest.
    if (lbMap && failed(addBound(BoundType::LB, i, lbMap, operands)))
      return failure();
    if (ubMap && failed(addBound(BoundType::UB, i, ubMap, operands)))
      return failure();
  }
  return success();
}

void FlatAffineValueConstraints::addAffineIfOpDomain(AffineIfOp ifOp) {
  IntegerSet set = ifOp.getIntegerSet();
  // Canonicalize set and operands to ensure unique values for
  // FlatAffineValueConstraints below and for early simplification.
  SmallVector<Value> operands(ifOp.getOperands());
  canonicalizeSetAndOperands(&set, &operands);

  // Create the base constraints from the integer set attached to ifOp.
  FailureOr<FlatAffineValueConstraints> cst =
      FlatAffineValueConstraints::create(set, operands);
  if (failed(cst)) {
    assert(false && "semi-affine integer sets are unsupported here");
    return;
  }

  // Merge the constraints from ifOp to the current domain. We need first merge
  // and align the IDs from both constraints, and then append the constraints
  // from the ifOp into the current one.
  mergeAndAlignVarsWithOther(0, &*cst);
  append(*cst);
}

namespace {
/// Limit the recursion depth for nested min/max definitions.
constexpr unsigned kMaxMinMaxExpansionDepth = 16;

/// Bound the number of expansions and candidate comparisons per bound.
constexpr unsigned kMaxMinMaxExpansions = 128;

/// Limit the number of alternatives that need pairwise containment checks.
constexpr unsigned kMaxDisjunctiveBranches = 16;

/// An affine bound and its SSA operands in dimension and symbol order.
struct BoundExpr {
  AffineMap map;
  SmallVector<Value, 4> operands;
};

/// A min/max operand and the way its alternatives constrain the bound.
struct ExpansionCandidate {
  unsigned operandIdx = 0;
  BoundExpr sub;
  bool isConjunctive = false;
};
} // namespace

/// Computes monotonicity of `expr` w.r.t. `target`: 0 = constant, +1 =
/// non-decreasing, -1 = non-increasing, std::nullopt = unknown.
static std::optional<int> getExprMonotonicity(AffineExpr expr,
                                              AffineExpr target) {
  if (expr == target)
    return 1;
  AffineBinaryOpExpr bin = dyn_cast<AffineBinaryOpExpr>(expr);
  if (!bin)
    return 0;

  std::optional<int> lhs = getExprMonotonicity(bin.getLHS(), target);
  std::optional<int> rhs = getExprMonotonicity(bin.getRHS(), target);
  if (lhs == 0 && rhs == 0)
    return 0;

  switch (expr.getKind()) {
  case AffineExprKind::Add:
    if (lhs == 0)
      return rhs;
    if (rhs == 0)
      return lhs;
    return (lhs && lhs == rhs) ? lhs : std::nullopt;
  case AffineExprKind::Mul:
    if (AffineConstantExpr cst = dyn_cast<AffineConstantExpr>(bin.getLHS())) {
      int64_t val = cst.getValue();
      if (val == 0)
        return 0;
      return rhs ? std::optional<int>(val > 0 ? *rhs : -*rhs) : std::nullopt;
    }
    if (AffineConstantExpr cst = dyn_cast<AffineConstantExpr>(bin.getRHS())) {
      int64_t val = cst.getValue();
      if (val == 0)
        return 0;
      return lhs ? std::optional<int>(val > 0 ? *lhs : -*lhs) : std::nullopt;
    }
    return std::nullopt;
  case AffineExprKind::FloorDiv:
  case AffineExprKind::CeilDiv:
    if (rhs == 0) {
      if (AffineConstantExpr cst = dyn_cast<AffineConstantExpr>(bin.getRHS());
          cst && cst.getValue() > 0)
        return lhs;
    }
    return std::nullopt;
  default:
    return std::nullopt;
  }
}

/// Fully composes, simplifies, and canonicalizes `map` and `operands`.
static void composeAndSimplifyMap(AffineMap &map,
                                  SmallVectorImpl<Value> &operands) {
  fullyComposeAffineMapAndOperands(&map, &operands);
  map = simplifyAffineMap(map);
  canonicalizeMapAndOperands(&map, &operands);
}

/// Returns true if `val` is a non-symbolic affine.min/max not yet in `cst`.
/// Checks the defining op first so normal operands skip `cst`/`isValidSymbol`.
static bool isExpandableMinMax(Value val,
                               const FlatAffineValueConstraints &cst) {
  return isa_and_nonnull<AffineMinOp, AffineMaxOp>(val.getDefiningOp()) &&
         !cst.containsVar(val) && !isValidSymbol(val);
}

/// Adds a precomposed bound without expandable min/max operands, updating `pos`
/// if appending dimension variables shifted symbol/local positions.
static LogicalResult addSimpleBound(FlatAffineValueConstraints &cst,
                                    BoundType type, unsigned &pos,
                                    AffineMap map, ArrayRef<Value> operands) {
  unsigned oldNumDims = cst.getNumDimVars();
  for (Value operand : operands) {
    if (failed(cst.addInductionVarOrTerminalSymbol(operand)))
      return failure();
  }
  if (pos >= oldNumDims)
    pos += cst.getNumDimVars() - oldNumDims;
  return cst.addBound(type, pos, cst.computeAlignedMap(map, operands));
}

/// Substitutes `operandIdx` of single-result `singleMap` with `branchIdx` of
/// `sub.map`, aligning dims/symbols and composing the resulting bound.
static BoundExpr substituteBranch(AffineMap singleMap,
                                  ArrayRef<Value> singleOperands,
                                  unsigned operandIdx, const BoundExpr &sub,
                                  unsigned branchIdx) {
  unsigned numDims = singleMap.getNumDims();
  unsigned numSyms = singleMap.getNumSymbols();
  unsigned subDims = sub.map.getNumDims();
  unsigned subSyms = sub.map.getNumSymbols();
  MLIRContext *ctx = singleMap.getContext();

  AffineExpr target = operandIdx < numDims
                          ? getAffineDimExpr(operandIdx, ctx)
                          : getAffineSymbolExpr(operandIdx - numDims, ctx);
  AffineExpr branch = sub.map.getResult(branchIdx)
                          .shiftDims(subDims, numDims)
                          .shiftSymbols(subSyms, numSyms);
  BoundExpr out;
  out.map = AffineMap::get(numDims + subDims, numSyms + subSyms,
                           singleMap.getResult(0).replace(target, branch), ctx);
  out.operands.reserve(numDims + subDims + numSyms + subSyms);
  out.operands.append(singleOperands.begin(), singleOperands.begin() + numDims);
  out.operands.append(sub.operands.begin(), sub.operands.begin() + subDims);
  out.operands.append(singleOperands.begin() + numDims, singleOperands.end());
  out.operands.append(sub.operands.begin() + subDims, sub.operands.end());
  composeAndSimplifyMap(out.map, out.operands);
  return out;
}

/// Picks an expandable affine.min/max operand from single-result `singleMap`,
/// preferring single-result or conjunctive expansions over disjunctive ones.
static std::optional<ExpansionCandidate>
selectExpansionCandidate(AffineMap singleMap, ArrayRef<Value> operands,
                         BoundType type,
                         const FlatAffineValueConstraints &cst) {
  AffineExpr expr = singleMap.getResult(0);
  unsigned numDims = singleMap.getNumDims();
  MLIRContext *ctx = singleMap.getContext();
  std::optional<ExpansionCandidate> fallback;

  for (unsigned i = 0, e = operands.size(); i < e; ++i) {
    if (!isExpandableMinMax(operands[i], cst))
      continue;
    Operation *defOp = operands[i].getDefiningOp();
    BoundExpr sub{
        isa<AffineMinOp>(defOp) ? cast<AffineMinOp>(defOp).getAffineMap()
                                : cast<AffineMaxOp>(defOp).getAffineMap(),
        SmallVector<Value, 4>(defOp->operand_begin(), defOp->operand_end())};
    composeAndSimplifyMap(sub.map, sub.operands);

    if (sub.map.getNumResults() == 0)
      return std::nullopt;
    if (sub.map.getNumResults() == 1)
      return ExpansionCandidate{i, std::move(sub), /*isConjunctive=*/true};
    if (type == BoundType::EQ)
      continue;

    AffineExpr target = i < numDims ? getAffineDimExpr(i, ctx)
                                    : getAffineSymbolExpr(i - numDims, ctx);
    std::optional<int> mono = getExprMonotonicity(expr, target);
    if (!mono || *mono == 0)
      continue;

    bool isEffectiveMax = isa<AffineMaxOp>(defOp) ? (*mono > 0) : (*mono < 0);
    bool isConjunctive = (type == BoundType::LB) == isEffectiveMax;
    if (isConjunctive)
      return ExpansionCandidate{i, std::move(sub), /*isConjunctive=*/true};
    if (!fallback)
      fallback = ExpansionCandidate{i, std::move(sub), /*isConjunctive=*/false};
  }
  return fallback;
}

/// Recursively expands non-symbol affine.min/max operands in precomposed
/// `(map, operands)`: conjunctive bounds expand directly, while disjunctive
/// bounds succeed only when exact single-branch equivalence is proven in `cst`.
static LogicalResult
addBoundWithMinMaxExpansion(FlatAffineValueConstraints &cst, BoundType type,
                            unsigned &pos, AffineMap map,
                            ArrayRef<Value> operands, unsigned depth,
                            unsigned &remainingBudget) {
  if (!llvm::any_of(operands,
                    [&](Value v) { return isExpandableMinMax(v, cst); }))
    return addSimpleBound(cst, type, pos, map, operands);

  unsigned numResults = map.getNumResults();
  if (numResults == 0)
    return success();

  // Add ordinary bounds first. They can rule out alternatives when a
  // remaining bound uses min/max in the opposite direction.
  if (numResults > 1) {
    // Equality requires a single result.
    if (type == BoundType::EQ)
      return failure();

    // Bound the number of result expressions we have to inspect.
    if (numResults > remainingBudget)
      return failure();

    unsigned numDims = map.getNumDims();
    SmallVector<unsigned, 4> expandableIdxs, simplePos, complexPos;
    for (unsigned i = 0, e = operands.size(); i < e; ++i)
      if (isExpandableMinMax(operands[i], cst))
        expandableIdxs.push_back(i);
    for (unsigned r = 0; r < numResults; ++r) {
      AffineExpr res = map.getResult(r);
      bool usesExpandable = llvm::any_of(expandableIdxs, [&](unsigned i) {
        return i < numDims ? res.isFunctionOfDim(i)
                           : res.isFunctionOfSymbol(i - numDims);
      });
      (usesExpandable ? complexPos : simplePos).push_back(r);
    }

    if (!simplePos.empty()) {
      AffineMap simpleMap = map.getSubMap(simplePos);
      SmallVector<Value, 4> simpleOperands(operands.begin(), operands.end());
      canonicalizeMapAndOperands(&simpleMap, &simpleOperands);
      if (failed(addSimpleBound(cst, type, pos, simpleMap, simpleOperands)))
        return failure();
    }
    for (unsigned r : complexPos) {
      AffineMap sliceMap = map.getSliceMap(r, 1);
      SmallVector<Value, 4> sliceOperands(operands.begin(), operands.end());
      composeAndSimplifyMap(sliceMap, sliceOperands);
      if (failed(addBoundWithMinMaxExpansion(
              cst, type, pos, sliceMap, sliceOperands, depth, remainingBudget)))
        return failure();
    }
    return success();
  }

  // Limit the length of a single chain of nested definitions.
  if (depth >= kMaxMinMaxExpansionDepth)
    return failure();

  // Sibling expansions share the same budget.
  if (remainingBudget == 0)
    return failure();

  std::optional<ExpansionCandidate> selected =
      selectExpansionCandidate(map, operands, type, cst);
  if (!selected)
    return failure();

  unsigned numBranches = selected->sub.map.getNumResults();
  if (numBranches > remainingBudget)
    return failure();
  --remainingBudget;

  if (selected->isConjunctive) {
    for (unsigned b = 0; b < numBranches; ++b) {
      BoundExpr branch = substituteBranch(map, operands, selected->operandIdx,
                                          selected->sub, b);
      if (failed(addBoundWithMinMaxExpansion(cst, type, pos, branch.map,
                                             branch.operands, depth + 1,
                                             remainingBudget)))
        return failure();
    }
    return success();
  }

  if (numBranches > kMaxDisjunctiveBranches)
    return failure();

  // Disjunctive case: D && (C_0 || ... || C_{k-1}) equals D && C_j iff for
  // every i != j, (D && !C_j && C_i) has no integer solutions.
  SmallVector<BoundExpr, 4> branches;
  branches.reserve(numBranches);
  for (unsigned b = 0; b < numBranches; ++b)
    branches.push_back(substituteBranch(map, operands, selected->operandIdx,
                                        selected->sub, b));

  BoundType negType = (type == BoundType::UB) ? BoundType::LB : BoundType::UB;
  for (unsigned cand = 0; cand < numBranches; ++cand) {
    FlatAffineValueConstraints negCandCst = cst;
    unsigned negPos = pos;
    if (failed(addBoundWithMinMaxExpansion(
            negCandCst, negType, negPos, branches[cand].map,
            branches[cand].operands, depth + 1, remainingBudget)))
      continue;

    bool subsumesAll = true;
    if (!negCandCst.isIntegerEmpty()) {
      for (unsigned other = 0; other < numBranches; ++other) {
        if (other == cand)
          continue;
        if (remainingBudget == 0)
          return failure();
        --remainingBudget;
        FlatAffineValueConstraints testCst = negCandCst;
        unsigned testPos = negPos;
        if (failed(addBoundWithMinMaxExpansion(
                testCst, type, testPos, branches[other].map,
                branches[other].operands, depth + 1, remainingBudget)) ||
            !testCst.isIntegerEmpty()) {
          subsumesAll = false;
          break;
        }
      }
    }

    if (subsumesAll) {
      FlatAffineValueConstraints candCst = cst;
      unsigned candPos = pos;
      if (succeeded(addBoundWithMinMaxExpansion(
              candCst, type, candPos, branches[cand].map,
              branches[cand].operands, depth + 1, remainingBudget))) {
        cst = std::move(candCst);
        pos = candPos;
        return success();
      }
    }
  }
  return failure();
}

/// Composes `boundMap` and `boundOperands` and adds the bound to `cst`, using
/// a clean copy only when expandable affine.min/max operands are present.
static LogicalResult addBoundImpl(FlatAffineValueConstraints &cst,
                                  BoundType type, unsigned &pos,
                                  AffineMap boundMap, ValueRange boundOperands,
                                  bool *usedMinMax) {
  AffineMap map = boundMap;
  SmallVector<Value, 4> operands(boundOperands.begin(), boundOperands.end());
  composeAndSimplifyMap(map, operands);

  if (!llvm::any_of(operands,
                    [&](Value v) { return isExpandableMinMax(v, cst); }))
    return addSimpleBound(cst, type, pos, map, operands);

  if (usedMinMax)
    *usedMinMax = true;
  FlatAffineValueConstraints working = cst;
  unsigned workingPos = pos;
  unsigned remainingBudget = kMaxMinMaxExpansions;
  if (failed(addBoundWithMinMaxExpansion(working, type, workingPos, map,
                                         operands, /*depth=*/0,
                                         remainingBudget)))
    return failure();
  cst = std::move(working);
  pos = workingPos;
  return success();
}

LogicalResult FlatAffineValueConstraints::addBound(BoundType type, unsigned pos,
                                                   AffineMap boundMap,
                                                   ValueRange boundOperands) {
  return addBoundImpl(*this, type, pos, boundMap, boundOperands);
}

// Adds slice lower bounds represented by lower bounds in 'lbMaps' and upper
// bounds in 'ubMaps' to each value in `values' that appears in the constraint
// system. Note that both lower/upper bounds share the same operand list
// 'operands'.
// This function assumes 'values.size' == 'lbMaps.size' == 'ubMaps.size', and
// skips any null AffineMaps in 'lbMaps' or 'ubMaps'.
// Note that both lower/upper bounds use operands from 'operands'.
// Returns failure for unimplemented cases such as semi-affine expressions or
// expressions with mod/floordiv.
LogicalResult FlatAffineValueConstraints::addSliceBounds(
    ArrayRef<Value> values, ArrayRef<AffineMap> lbMaps,
    ArrayRef<AffineMap> ubMaps, ArrayRef<Value> operands) {
  assert(values.size() == lbMaps.size());
  assert(lbMaps.size() == ubMaps.size());

  for (unsigned i = 0, e = lbMaps.size(); i < e; ++i) {
    unsigned pos;
    if (!findVar(values[i], &pos))
      continue;

    AffineMap lbMap = lbMaps[i];
    AffineMap ubMap = ubMaps[i];
    assert(!lbMap || lbMap.getNumInputs() == operands.size());
    assert(!ubMap || ubMap.getNumInputs() == operands.size());

    // Check if this slice is just an equality along this dimension.
    if (lbMap && ubMap && lbMap.getNumResults() == 1 &&
        ubMap.getNumResults() == 1 &&
        lbMap.getResult(0) + 1 == ubMap.getResult(0)) {
      if (failed(addBound(BoundType::EQ, pos, lbMap, operands)))
        return failure();
      continue;
    }

    // If lower or upper bound maps are null or provide no results, it implies
    // that the source loop was not at all sliced, and the entire loop will be a
    // part of the slice.
    if (lbMap && lbMap.getNumResults() != 0 && ubMap &&
        ubMap.getNumResults() != 0) {
      if (failed(addBound(BoundType::LB, pos, lbMap, operands)))
        return failure();
      if (failed(addBound(BoundType::UB, pos, ubMap, operands)))
        return failure();
    } else {
      auto loop = getForInductionVarOwner(values[i]);
      if (failed(this->addAffineForOpDomain(loop)))
        return failure();
    }
  }
  return success();
}

LogicalResult
FlatAffineValueConstraints::composeMap(const AffineValueMap *vMap) {
  return composeMatchingMap(
      computeAlignedMap(vMap->getAffineMap(), vMap->getOperands()));
}

// Turn a symbol into a dimension.
static void turnSymbolIntoDim(FlatAffineValueConstraints *cst, Value value) {
  unsigned pos;
  if (cst->findVar(value, &pos) && pos >= cst->getNumDimVars() &&
      pos < cst->getNumDimAndSymbolVars()) {
    cst->swapVar(pos, cst->getNumDimVars());
    cst->setDimSymbolSeparation(cst->getNumSymbolVars() - 1);
  }
}

// Changes all symbol variables which are loop IVs to dim variables.
void FlatAffineValueConstraints::convertLoopIVSymbolsToDims() {
  // Gather all symbols which are loop IVs.
  SmallVector<Value, 4> loopIVs;
  for (unsigned i = getNumDimVars(), e = getNumDimAndSymbolVars(); i < e; i++) {
    if (hasValue(i) && getForInductionVarOwner(getValue(i)))
      loopIVs.push_back(getValue(i));
  }
  // Turn each symbol in 'loopIVs' into a dim variable.
  for (auto iv : loopIVs) {
    turnSymbolIntoDim(this, iv);
  }
}

void FlatAffineValueConstraints::getIneqAsAffineValueMap(
    unsigned pos, unsigned ineqPos, AffineValueMap &vmap,
    MLIRContext *context) const {
  unsigned numDims = getNumDimVars();
  unsigned numSyms = getNumSymbolVars();

  assert(pos < numDims && "invalid position");
  assert(ineqPos < getNumInequalities() && "invalid inequality position");

  // Get expressions for local vars.
  SmallVector<AffineExpr, 8> memo(getNumVars(), AffineExpr());
  if (failed(computeLocalVars(memo, context)))
    assert(false &&
           "one or more local exprs do not have an explicit representation");
  auto localExprs = ArrayRef<AffineExpr>(memo).take_back(getNumLocalVars());

  // Compute the AffineExpr lower/upper bound for this inequality.
  SmallVector<int64_t, 8> inequality = getInequality64(ineqPos);
  SmallVector<int64_t, 8> bound;
  bound.reserve(getNumCols() - 1);
  // Everything other than the coefficient at `pos`.
  bound.append(inequality.begin(), inequality.begin() + pos);
  bound.append(inequality.begin() + pos + 1, inequality.end());

  if (inequality[pos] > 0)
    // Lower bound.
    llvm::transform(bound, bound.begin(), std::negate<int64_t>());
  else
    // Upper bound (which is exclusive).
    bound.back() += 1;

  // Convert to AffineExpr (tree) form.
  auto boundExpr = getAffineExprFromFlatForm(bound, numDims - 1, numSyms,
                                             localExprs, context);

  // Get the values to bind to this affine expr (all dims and symbols).
  SmallVector<Value, 4> operands;
  getValues(0, pos, &operands);
  SmallVector<Value, 4> trailingOperands;
  getValues(pos + 1, getNumDimAndSymbolVars(), &trailingOperands);
  operands.append(trailingOperands.begin(), trailingOperands.end());
  vmap.reset(AffineMap::get(numDims - 1, numSyms, boundExpr), operands);
}

FlatAffineValueConstraints FlatAffineRelation::getDomainSet() const {
  FlatAffineValueConstraints domain = *this;
  // Convert all range variables to local variables.
  domain.convertToLocal(VarKind::SetDim, getNumDomainDims(),
                        getNumDomainDims() + getNumRangeDims());
  return domain;
}

FlatAffineValueConstraints FlatAffineRelation::getRangeSet() const {
  FlatAffineValueConstraints range = *this;
  // Convert all domain variables to local variables.
  range.convertToLocal(VarKind::SetDim, 0, getNumDomainDims());
  return range;
}

void FlatAffineRelation::compose(const FlatAffineRelation &other) {
  assert(getNumDomainDims() == other.getNumRangeDims() &&
         "Domain of this and range of other do not match");
  assert(space.getDomainSpace().isAligned(other.getSpace().getRangeSpace()) &&
         "Values of domain of this and range of other do not match");

  FlatAffineRelation rel = other;

  // Convert `rel` from
  //    [otherDomain] -> [otherRange]
  // to
  //    [otherDomain] -> [otherRange thisRange]
  // and `this` from
  //    [thisDomain] -> [thisRange]
  // to
  //    [otherDomain thisDomain] -> [thisRange].
  unsigned removeDims = rel.getNumRangeDims();
  insertDomainVar(0, rel.getNumDomainDims());
  rel.appendRangeVar(getNumRangeDims());

  // Merge symbol and local variables.
  mergeSymbolVars(rel);
  mergeLocalVars(rel);

  // Convert `rel` from [otherDomain] -> [otherRange thisRange] to
  // [otherDomain] -> [thisRange] by converting first otherRange range vars
  // to local vars.
  rel.convertToLocal(VarKind::SetDim, rel.getNumDomainDims(),
                     rel.getNumDomainDims() + removeDims);
  // Convert `this` from [otherDomain thisDomain] -> [thisRange] to
  // [otherDomain] -> [thisRange] by converting last thisDomain domain vars
  // to local vars.
  convertToLocal(VarKind::SetDim, getNumDomainDims() - removeDims,
                 getNumDomainDims());

  auto thisMaybeValues = getMaybeValues(VarKind::SetDim);
  auto relMaybeValues = rel.getMaybeValues(VarKind::SetDim);

  // Add and match domain of `rel` to domain of `this`.
  for (unsigned i = 0, e = rel.getNumDomainDims(); i < e; ++i)
    if (relMaybeValues[i].has_value())
      setValue(i, *relMaybeValues[i]);
  // Add and match range of `this` to range of `rel`.
  for (unsigned i = 0, e = getNumRangeDims(); i < e; ++i) {
    unsigned rangeIdx = rel.getNumDomainDims() + i;
    if (thisMaybeValues[rangeIdx].has_value())
      rel.setValue(rangeIdx, *thisMaybeValues[rangeIdx]);
  }

  // Append `this` to `rel` and simplify constraints.
  rel.append(*this);
  rel.removeRedundantLocalVars();

  *this = std::move(rel);
}

void FlatAffineRelation::inverse() {
  unsigned oldDomain = getNumDomainDims();
  unsigned oldRange = getNumRangeDims();
  // Add new range vars.
  appendRangeVar(oldDomain);
  // Swap new vars with domain.
  for (unsigned i = 0; i < oldDomain; ++i)
    swapVar(i, oldDomain + oldRange + i);
  // Remove the swapped domain.
  removeVarRange(0, oldDomain);
  // Set domain and range as inverse.
  numDomainDims = oldRange;
  numRangeDims = oldDomain;
}

void FlatAffineRelation::insertDomainVar(unsigned pos, unsigned num) {
  assert(pos <= getNumDomainDims() &&
         "Var cannot be inserted at invalid position");
  insertDimVar(pos, num);
  numDomainDims += num;
}

void FlatAffineRelation::insertRangeVar(unsigned pos, unsigned num) {
  assert(pos <= getNumRangeDims() &&
         "Var cannot be inserted at invalid position");
  insertDimVar(getNumDomainDims() + pos, num);
  numRangeDims += num;
}

void FlatAffineRelation::appendDomainVar(unsigned num) {
  insertDimVar(getNumDomainDims(), num);
  numDomainDims += num;
}

void FlatAffineRelation::appendRangeVar(unsigned num) {
  insertDimVar(getNumDimVars(), num);
  numRangeDims += num;
}

void FlatAffineRelation::removeVarRange(VarKind kind, unsigned varStart,
                                        unsigned varLimit) {
  assert(varLimit <= getNumVarKind(kind));
  if (varStart >= varLimit)
    return;

  FlatAffineValueConstraints::removeVarRange(kind, varStart, varLimit);

  // If kind is not SetDim, domain and range don't need to be updated.
  if (kind != VarKind::SetDim)
    return;

  // Compute number of domain and range variables to remove. This is done by
  // intersecting the range of domain/range vars with range of vars to remove.
  unsigned intersectDomainLHS = std::min(varLimit, getNumDomainDims());
  unsigned intersectDomainRHS = varStart;
  unsigned intersectRangeLHS = std::min(varLimit, getNumDimVars());
  unsigned intersectRangeRHS = std::max(varStart, getNumDomainDims());

  if (intersectDomainLHS > intersectDomainRHS)
    numDomainDims -= intersectDomainLHS - intersectDomainRHS;
  if (intersectRangeLHS > intersectRangeRHS)
    numRangeDims -= intersectRangeLHS - intersectRangeRHS;
}

LogicalResult mlir::affine::getRelationFromMap(AffineMap &map,
                                               IntegerRelation &rel) {
  // Get flattened affine expressions.
  std::vector<SmallVector<int64_t, 8>> flatExprs;
  FlatAffineValueConstraints localVarCst;
  if (failed(getFlattenedAffineExprs(map, &flatExprs, &localVarCst)))
    return failure();

  const unsigned oldDimNum = localVarCst.getNumDimVars();
  const unsigned oldCols = localVarCst.getNumCols();
  const unsigned numRangeVars = map.getNumResults();
  const unsigned numDomainVars = map.getNumDims();

  // Add range as the new expressions.
  localVarCst.appendDimVar(numRangeVars);

  // Add identifiers to the local constraints as getFlattenedAffineExprs creates
  // a FlatLinearConstraints with no identifiers.
  for (unsigned i = 0, e = localVarCst.getNumDimAndSymbolVars(); i < e; ++i)
    localVarCst.setValue(i, Value());

  // Add equalities between source and range.
  SmallVector<int64_t, 8> eq(localVarCst.getNumCols());
  for (unsigned i = 0, e = map.getNumResults(); i < e; ++i) {
    // Zero fill.
    llvm::fill(eq, 0);
    // Fill equality.
    for (unsigned j = 0, f = oldDimNum; j < f; ++j)
      eq[j] = flatExprs[i][j];
    for (unsigned j = oldDimNum, f = oldCols; j < f; ++j)
      eq[j + numRangeVars] = flatExprs[i][j];
    // Set this dimension to -1 to equate lhs and rhs and add equality.
    eq[numDomainVars + i] = -1;
    localVarCst.addEquality(eq);
  }

  rel = std::move(localVarCst);
  return success();
}

LogicalResult mlir::affine::getRelationFromMap(const AffineValueMap &map,
                                               IntegerRelation &rel) {

  AffineMap affineMap = map.getAffineMap();
  if (failed(getRelationFromMap(affineMap, rel)))
    return failure();

  // Set identifiers for domain and symbol variables.
  for (unsigned i = 0, e = affineMap.getNumDims(); i < e; ++i)
    rel.setId(VarKind::SetDim, i, Identifier(map.getOperand(i)));

  const unsigned mapNumResults = affineMap.getNumResults();
  for (unsigned i = 0, e = rel.getNumSymbolVars(); i < e; ++i)
    rel.setId(
        VarKind::Symbol, i,
        Identifier(map.getOperand(rel.getNumDimVars() + i - mapNumResults)));

  return success();
}
