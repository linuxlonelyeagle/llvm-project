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
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include <iterator>
#include <optional>
#include <utility>

#define DEBUG_TYPE "affine-value-analysis"

using namespace mlir;
using namespace mlir::affine;
using namespace mlir::presburger;

namespace {
/// Limits the recursion depth for nested min/max bound expansion.
constexpr unsigned kMaxMinMaxExpansionDepth = 16;

/// Bounds the number of expansions and candidate comparisons per bound.
constexpr unsigned kMaxMinMaxExpansions = 128;

/// Limits the number of alternatives checked in disjunctive subsumption.
constexpr unsigned kMaxDisjunctiveBranches = 16;

/// An affine bound and its SSA operands in dimension and symbol order.
struct BoundExpr {
  AffineMap map;
  SmallVector<Value, 4> operands;
};

/// A min/max operand and how its alternatives constrain the enclosing bound.
struct ExpansionCandidate {
  unsigned operandIdx = 0;
  BoundExpr sub;
  bool isConjunctive = false;
};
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

static LogicalResult
addAffineForDomain(FlatAffineValueConstraints &domain, AffineForOp forOp,
                   AffineValueAnalysis *analysis = nullptr);
static LogicalResult
addAffineParallelDomain(FlatAffineValueConstraints &domain,
                        AffineParallelOp parallelOp,
                        AffineValueAnalysis *analysis = nullptr);

/// Computes monotonicity of `expr` with respect to `target`: 0 = constant,
/// +1 = non-decreasing, -1 = non-increasing, std::nullopt = unknown.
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

/// Returns true if `val` is a non-symbolic affine.min/max not yet in `cst`.
static bool isExpandableMinMax(Value val,
                               const FlatAffineValueConstraints &cst) {
  return isa_and_nonnull<AffineMinOp, AffineMaxOp>(val.getDefiningOp()) &&
         !cst.containsVar(val) && !isValidSymbol(val);
}

/// Adds an outer loop IV (and its single-polyhedron domain) or a valid symbol
/// to `cst` if `val` is not already present.
static LogicalResult
addInductionVarOrTerminalSymbol(FlatAffineValueConstraints &cst, Value val) {
  if (cst.containsVar(val))
    return success();

  // Callers compose affine.apply definitions before adding bounds.
  if (val.getDefiningOp<AffineApplyOp>() ||
      (!isValidSymbol(val) && !isAffineInductionVar(val))) {
    LLVM_DEBUG(llvm::dbgs()
               << "only valid terminal symbols and affine IVs supported\n");
    return failure();
  }

  if (AffineForOp loop = getForInductionVarOwner(val)) {
    cst.appendDimVar(val);
    if (failed(addAffineForDomain(cst, loop))) {
      LLVM_DEBUG(
          loop.emitWarning("failed to add domain info to constraint system"));
      return failure();
    }
    return success();
  }

  if (AffineParallelOp parallel = getAffineParallelInductionVarOwner(val)) {
    cst.appendDimVar(parallel.getIVs());
    if (failed(addAffineParallelDomain(cst, parallel))) {
      LLVM_DEBUG(parallel.emitWarning(
          "failed to add domain info to constraint system"));
      return failure();
    }
    return success();
  }

  return addValidSymbolToCst(cst, val);
}

/// Adds a precomposed bound without expandable min/max operands, updating `pos`
/// if appending outer loop dimensions shifted symbol or local positions.
static LogicalResult addSimpleBound(FlatAffineValueConstraints &cst,
                                    BoundType type, unsigned &pos,
                                    AffineMap map, ArrayRef<Value> operands) {
  unsigned oldNumDims = cst.getNumDimVars();
  for (Value operand : operands) {
    if (failed(addInductionVarOrTerminalSymbol(cst, operand)))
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
  composeAndSimplifyAffineMap(out.map, out.operands);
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
    composeAndSimplifyAffineMap(sub.map, sub.operands);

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

  // Add ordinary bounds first so they can prune opposite-direction branches.
  if (numResults > 1) {
    if (type == BoundType::EQ)
      return failure();
    if (numResults > remainingBudget)
      return failure();

    unsigned numDims = map.getNumDims();
    SmallVector<unsigned, 4> expandableIdxs, simplePos, complexPos;
    for (unsigned i = 0, e = operands.size(); i < e; ++i) {
      if (isExpandableMinMax(operands[i], cst))
        expandableIdxs.push_back(i);
    }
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
      composeAndSimplifyAffineMap(sliceMap, sliceOperands);
      if (failed(addBoundWithMinMaxExpansion(
              cst, type, pos, sliceMap, sliceOperands, depth, remainingBudget)))
        return failure();
    }
    return success();
  }

  if (depth >= kMaxMinMaxExpansionDepth || remainingBudget == 0)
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
  for (unsigned b = 0; b < numBranches; ++b) {
    branches.push_back(substituteBranch(map, operands, selected->operandIdx,
                                        selected->sub, b));
  }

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

/// Adds a single-polyhedron bound to `cst`, expanding affine.min/max operands
/// on a clean copy and reporting via `usedMinMax` when expansion was attempted.
static LogicalResult addSinglePolyBound(FlatAffineValueConstraints &cst,
                                        BoundType type, unsigned &pos,
                                        AffineMap boundMap,
                                        ValueRange boundOperands,
                                        bool *usedMinMax = nullptr) {
  if (boundMap.isSingleConstant()) {
    int64_t val = boundMap.getSingleConstantResult();
    cst.addBound(type, pos, type == BoundType::UB ? val - 1 : val);
    return success();
  }

  AffineMap map = boundMap;
  SmallVector<Value, 4> operands(boundOperands.begin(), boundOperands.end());
  composeAndSimplifyAffineMap(map, operands);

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

/// Registers min/max operands of `(map, operands)` into `analysis` and adds
/// the bound to `cst` using the registered temporary dimensions.
static LogicalResult addRegisteredBound(FlatAffineValueConstraints &cst,
                                        AffineValueAnalysis &analysis,
                                        BoundType type, unsigned pos,
                                        AffineMap map, ValueRange operands) {
  SmallVector<Value, 4> composedOperands(operands.begin(), operands.end());
  composeAndSimplifyAffineMap(map, composedOperands);
  if (failed(analysis.registerValues(composedOperands)))
    return failure();
  return cst.addBound(type, pos, map, composedOperands);
}

/// Adds a lower/upper bound pair for `pos`. Tries single-polyhedron expansion
/// first (retrying UB-first when a min/max lower bound fails so it can use the
/// upper bound), and falls back to piecewise registration on `analysis` only
/// for the side(s) that still fail min/max expansion.
static LogicalResult addBoundPair(FlatAffineValueConstraints &cst, unsigned pos,
                                  AffineMap lbMap, ValueRange lbOperands,
                                  AffineMap ubMap, ValueRange ubOperands,
                                  AffineValueAnalysis *analysis = nullptr) {
  auto addSide = [&](BoundType type, unsigned &curPos, AffineMap map,
                     ValueRange operands) -> LogicalResult {
    bool usedMinMax = false;
    if (succeeded(
            addSinglePolyBound(cst, type, curPos, map, operands, &usedMinMax)))
      return success();
    if (!analysis || !usedMinMax)
      return failure();
    return addRegisteredBound(cst, *analysis, type, curPos, map, operands);
  };

  unsigned curPos = pos;
  bool lbUsedMinMax = false;
  if (succeeded(addSinglePolyBound(cst, BoundType::LB, curPos, lbMap,
                                   lbOperands, &lbUsedMinMax)))
    return addSide(BoundType::UB, curPos, ubMap, ubOperands);

  // Only retry UB-first when LB failed inside min/max expansion, where `cst`
  // is guaranteed unmodified.
  if (!lbUsedMinMax)
    return failure();

  if (failed(addSide(BoundType::UB, curPos, ubMap, ubOperands)))
    return failure();
  return addSide(BoundType::LB, curPos, lbMap, lbOperands);
}

/// Adds constraints (including constant-LB stride) for `forOp` to `domain`.
/// When `analysis` is non-null, enforces unit step and allows piecewise
/// min/max registration.
static LogicalResult addAffineForDomain(FlatAffineValueConstraints &domain,
                                        AffineForOp forOp,
                                        AffineValueAnalysis *analysis) {
  int64_t step = forOp.getStepAsInt();
  if (analysis && step != 1)
    return failure();

  unsigned pos = 0;
  if (!domain.findVar(forOp.getInductionVar(), &pos))
    return failure();

  if (step != 1) {
    if (!forOp.hasConstantLowerBound()) {
      LLVM_DEBUG(forOp.emitWarning("domain conservatively approximated"));
    } else {
      // Encode (iv - lb) % step = 0 via q = (iv - lb) floordiv step and
      // (iv - lb) - step * q = 0.
      SmallVector<int64_t, 8> dividend(domain.getNumCols(), 0);
      int64_t lb = forOp.getConstantLowerBound();
      dividend[pos] = 1;
      dividend.back() -= lb;
      unsigned qPos = domain.addLocalFloorDiv(dividend, step);

      SmallVector<int64_t, 8> eq(domain.getNumCols(), 0);
      eq[pos] = 1;
      eq.back() -= lb;
      eq[qPos] = -step;
      domain.addEquality(eq);
    }
  }

  return addBoundPair(domain, pos, forOp.getLowerBoundMap(),
                      forOp.getLowerBoundOperands(), forOp.getUpperBoundMap(),
                      forOp.getUpperBoundOperands(), analysis);
}

/// Adds constraints for `parallelOp` to `domain`. When `analysis` is non-null,
/// enforces unit steps and allows piecewise min/max registration.
static LogicalResult addAffineParallelDomain(FlatAffineValueConstraints &domain,
                                             AffineParallelOp parallelOp,
                                             AffineValueAnalysis *analysis) {
  if (analysis && !llvm::all_of(parallelOp.getSteps(),
                                [](int64_t step) { return step == 1; }))
    return failure();

  ValueRange ivs = parallelOp.getIVs();
  for (unsigned ivPos = 0, e = ivs.size(); ivPos < e; ++ivPos) {
    unsigned pos = 0;
    if (!domain.findVar(ivs[ivPos], &pos))
      return failure();
    if (failed(addBoundPair(domain, pos, parallelOp.getLowerBoundMap(ivPos),
                            parallelOp.getLowerBoundsOperands(),
                            parallelOp.getUpperBoundMap(ivPos),
                            parallelOp.getUpperBoundsOperands(), analysis)))
      return failure();
  }
  return success();
}

LogicalResult
mlir::affine::addAffineLoopDomain(FlatAffineValueConstraints &domain,
                                  Operation *op) {
  FlatAffineValueConstraints working = domain;
  if (AffineForOp forOp = dyn_cast_or_null<AffineForOp>(op)) {
    if (failed(addAffineForDomain(working, forOp)))
      return failure();
  } else if (AffineParallelOp parallelOp =
                 dyn_cast_or_null<AffineParallelOp>(op)) {
    if (failed(addAffineParallelDomain(working, parallelOp)))
      return failure();
  } else {
    return failure();
  }
  domain = std::move(working);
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
  if (!baseCst.getSpace().isUsingIds())
    baseCst.resetIds();
}

FailureOr<AffineValueAnalysis>
AffineValueAnalysis::createForOps(ArrayRef<Operation *> ops,
                                  Operation *accessOp, Options options) {
  SmallVector<Value, 4> indices;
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
    if (failed(registerValueImpl(val, /*depth=*/0))) {
      baseCst.truncate(counts);
      minMaxDefs.truncate(numDefs);
      return failure();
    }
  }
  return success();
}

LogicalResult AffineValueAnalysis::registerValueImpl(Value val,
                                                     unsigned depth) {
  if (depth > options.maxTraversalDepth)
    return failure();
  if (!val)
    return failure();
  if (baseCst.containsVar(val))
    return success();

  Operation *defOp = val.getDefiningOp();
  if (AffineApplyOp applyOp = dyn_cast_or_null<AffineApplyOp>(defOp)) {
    AffineMap map = applyOp.getAffineMap();
    SmallVector<Value, 4> operands(applyOp.getOperands().begin(),
                                   applyOp.getOperands().end());
    composeAndSimplifyAffineMap(map, operands);
    for (Value operand : operands) {
      if (failed(registerValueImpl(operand, depth + 1)))
        return failure();
    }
    return success();
  }

  if (isa_and_nonnull<AffineMinOp, AffineMaxOp>(defOp) && !isValidSymbol(val)) {
    AffineMap map = isa<AffineMinOp>(defOp)
                        ? cast<AffineMinOp>(defOp).getAffineMap()
                        : cast<AffineMaxOp>(defOp).getAffineMap();
    SmallVector<Value, 4> operands(defOp->operand_begin(),
                                   defOp->operand_end());
    composeAndSimplifyAffineMap(map, operands);
    if (map.getNumResults() == 0)
      return failure();

    for (Value operand : operands) {
      if (failed(registerValueImpl(operand, depth + 1)))
        return failure();
    }

    if (minMaxDefs.size() >= options.maxMinMaxOps)
      return failure();

    // Locals cannot carry SSA identifiers. Use a temporary dimension while
    // building constraints, then convert it to a local in the final result.
    baseCst.appendDimVar(val);
    minMaxDefs.push_back(
        MinMaxDef{val, map, std::move(operands), isa<AffineMaxOp>(defOp)});
    return success();
  }

  return addValidSymbolToCst(baseCst, val);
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
  if (AffineForOp forOp = dyn_cast<AffineForOp>(op))
    return addAffineForDomain(baseCst, forOp, this);
  if (AffineParallelOp parallelOp = dyn_cast<AffineParallelOp>(op))
    return addAffineParallelDomain(baseCst, parallelOp, this);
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

LogicalResult AffineValueAnalysis::expandMinMaxDefs(
    const FlatAffineValueConstraints &curCst, unsigned defIndex,
    unsigned &visitedNodes,
    SmallVectorImpl<FlatAffineValueConstraints> &branches) const {
  if (defIndex == minMaxDefs.size()) {
    // The number of non-empty branches can grow exponentially. Fail the
    // expansion if keeping this branch would exceed the limit, since dropping
    // it would omit valid integer points.
    if (branches.size() >= options.maxBranches)
      return failure();
    branches.push_back(curCst);
    return success();
  }

  const MinMaxDef &def = minMaxDefs[defIndex];
  unsigned rPos = 0;
  if (!curCst.findVar(def.value, &rPos))
    return failure();
  AffineMap alignedMap = curCst.computeAlignedMap(def.map, def.operands);
  unsigned numResults = alignedMap.getNumResults();
  BoundType cmpType = def.isMax ? BoundType::LB : BoundType::UB;

  // Each row gives the constraints for one branch of x = max(a, b, c).
  //
  //   Branch 0    x = a    x >= b   x >= c
  //   Branch 1    x > a    x = b    x >= c
  //   Branch 2    x > a    x > b    x = c
  //
  // Strict comparisons with earlier candidates give ties to the first one.
  // For min, reverse the inequalities.
  for (unsigned b = 0; b < numResults; ++b) {
    if (visitedNodes >= options.maxNodes)
      return failure();
    ++visitedNodes;

    FlatAffineValueConstraints branchCst = curCst;
    if (b > 0 &&
        failed(branchCst.addBound(cmpType, rPos, alignedMap.getSliceMap(0, b),
                                  /*isClosedBound=*/false)))
      return failure();
    if (failed(branchCst.addBound(BoundType::EQ, rPos,
                                  alignedMap.getSliceMap(b, 1),
                                  /*isClosedBound=*/true)))
      return failure();
    if (b + 1 < numResults &&
        failed(branchCst.addBound(
            cmpType, rPos, alignedMap.getSliceMap(b + 1, numResults - b - 1),
            /*isClosedBound=*/true)))
      return failure();

    if (branchCst.isIntegerEmpty())
      continue;

    if (failed(
            expandMinMaxDefs(branchCst, defIndex + 1, visitedNodes, branches)))
      return failure();
  }
  return success();
}

LogicalResult AffineValueAnalysis::expand(
    SmallVectorImpl<FlatAffineValueConstraints> &branches) const {
  if (baseCst.isIntegerEmpty())
    return success();
  unsigned visitedNodes = 0;
  return expandMinMaxDefs(baseCst, /*defIndex=*/0, visitedNodes, branches);
}

LogicalResult AffineValueAnalysis::buildDomainSet(PresburgerSet &domain) const {
  SmallVector<FlatAffineValueConstraints, 4> branches;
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
  SmallVector<Value, 8> composedOperands(accessValueMap.getOperands().begin(),
                                         accessValueMap.getOperands().end());
  composeAndSimplifyAffineMap(composedMap, composedOperands);

  if (failed(registerValues(composedOperands)))
    return failure();

  // Alignment requires a column for every remaining operand.
  for (Value operand : composedOperands)
    if (!baseCst.containsVar(operand))
      return failure();

  SmallVector<FlatAffineValueConstraints, 4> branches;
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
