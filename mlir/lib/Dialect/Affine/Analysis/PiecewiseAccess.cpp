//===- PiecewiseAccess.cpp - Piecewise affine domain/access analysis ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements piecewise PresburgerSet / PresburgerRelation builders
// for affine loop nests and memref accesses involving IV-dependent
// affine.min/affine.max operations.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Analysis/Presburger/PresburgerRelation.h"
#include "mlir/Analysis/Presburger/PresburgerSpace.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/IntegerSet.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <iterator>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::affine;
using namespace mlir::presburger;

namespace {
/// Maximum number of distinct affine.min/max SSA values expanded in one call.
constexpr unsigned kMaxPiecewiseMinMaxOps = 16;

/// Maximum number of non-empty disjuncts produced by piecewise expansion.
constexpr unsigned kMaxPiecewiseBranches = 64;

/// Maximum number of branch states evaluated during piecewise expansion.
constexpr unsigned kMaxPiecewiseNodes = 256;

/// Maximum recursion depth when collecting nested affine.apply/min/max ops.
constexpr unsigned kMaxTraversalDepth = 16;

/// Precomposed representation of an IV-dependent affine.min/affine.max SSA op.
struct MinMaxInfo {
  Value result;
  AffineMap map;
  SmallVector<Value, 4> operands;
  bool isMax = false;
};
} // namespace

/// Fully composes, simplifies, and canonicalizes `map` and `operands`.
static void composeAndSimplifyMap(AffineMap &map,
                                  SmallVectorImpl<Value> &operands) {
  fullyComposeAffineMapAndOperands(&map, &operands);
  map = simplifyAffineMap(map);
  canonicalizeMapAndOperands(&map, &operands);
}

/// Validates that `ops` are supported on the piecewise path. Non-unit steps,
/// unsupported op kinds, and accesses inside an `affine.if` else region are
/// rejected.
static LogicalResult validatePiecewiseOps(ArrayRef<Operation *> ops,
                                          Operation *accessOp = nullptr) {
  for (Operation *op : ops) {
    if (AffineForOp forOp = dyn_cast<AffineForOp>(op)) {
      if (forOp.getStepAsInt() != 1)
        return failure();
    } else if (AffineParallelOp parallelOp = dyn_cast<AffineParallelOp>(op)) {
      if (!llvm::all_of(parallelOp.getSteps(),
                        [](int64_t step) { return step == 1; }))
        return failure();
    } else if (AffineIfOp ifOp = dyn_cast<AffineIfOp>(op)) {
      if (accessOp && ifOp.hasElse() &&
          ifOp.getElseRegion().isAncestor(accessOp->getParentRegion()))
        return failure();
    } else {
      return failure();
    }
  }
  return success();
}

/// Recursively collects non-symbolic affine.min/max SSA values reachable from
/// `val` (including through affine.apply ops) in topological dependency order.
static LogicalResult
collectMinMaxOps(Value val, const FlatAffineValueConstraints &existingCst,
                 DenseSet<Value> &visited,
                 SmallVectorImpl<MinMaxInfo> &minMaxList, unsigned depth) {
  if (depth > kMaxTraversalDepth)
    return failure();
  if (!val || visited.contains(val) || existingCst.containsVar(val))
    return success();

  Operation *defOp = val.getDefiningOp();
  if (!defOp) {
    visited.insert(val);
    return success();
  }

  if (AffineApplyOp applyOp = dyn_cast<AffineApplyOp>(defOp)) {
    visited.insert(val);
    for (Value operand : applyOp.getOperands()) {
      if (failed(collectMinMaxOps(operand, existingCst, visited, minMaxList,
                                  depth + 1)))
        return failure();
    }
    return success();
  }

  if (isa<AffineMinOp, AffineMaxOp>(defOp) && !isValidSymbol(val)) {
    visited.insert(val);
    AffineMap map = isa<AffineMinOp>(defOp)
                        ? cast<AffineMinOp>(defOp).getAffineMap()
                        : cast<AffineMaxOp>(defOp).getAffineMap();
    SmallVector<Value, 4> operands(defOp->operand_begin(),
                                   defOp->operand_end());
    composeAndSimplifyMap(map, operands);
    if (map.getNumResults() == 0)
      return failure();

    for (Value operand : operands) {
      if (failed(collectMinMaxOps(operand, existingCst, visited, minMaxList,
                                  depth + 1)))
        return failure();
    }

    if (minMaxList.size() >= kMaxPiecewiseMinMaxOps)
      return failure();
    minMaxList.push_back(
        MinMaxInfo{val, map, std::move(operands), isa<AffineMaxOp>(defOp)});
    return success();
  }

  visited.insert(val);
  return success();
}

/// Collects all expandable affine.min/max ops reachable from the bound and
/// condition operands of `ops`.
static LogicalResult collectMinMaxOpsFromAffineOps(
    ArrayRef<Operation *> ops, const FlatAffineValueConstraints &existingCst,
    DenseSet<Value> &visited, SmallVectorImpl<MinMaxInfo> &minMaxList) {
  for (Operation *op : ops) {
    if (AffineForOp forOp = dyn_cast<AffineForOp>(op)) {
      for (Value operand : forOp.getLowerBoundOperands())
        if (failed(collectMinMaxOps(operand, existingCst, visited, minMaxList,
                                    /*depth=*/0)))
          return failure();
      for (Value operand : forOp.getUpperBoundOperands())
        if (failed(collectMinMaxOps(operand, existingCst, visited, minMaxList,
                                    /*depth=*/0)))
          return failure();
    } else if (AffineParallelOp parallelOp = dyn_cast<AffineParallelOp>(op)) {
      for (Value operand : parallelOp.getLowerBoundsOperands())
        if (failed(collectMinMaxOps(operand, existingCst, visited, minMaxList,
                                    /*depth=*/0)))
          return failure();
      for (Value operand : parallelOp.getUpperBoundsOperands())
        if (failed(collectMinMaxOps(operand, existingCst, visited, minMaxList,
                                    /*depth=*/0)))
          return failure();
    } else if (AffineIfOp ifOp = dyn_cast<AffineIfOp>(op)) {
      for (Value operand : ifOp.getOperands())
        if (failed(collectMinMaxOps(operand, existingCst, visited, minMaxList,
                                    /*depth=*/0)))
          return failure();
    }
  }
  return success();
}

/// Adds constraints of `ifOp` to `cst`, returning failure if its integer set
/// cannot be flattened (e.g., semi-affine expressions).
static LogicalResult addAffineIfOpDomainChecked(FlatAffineValueConstraints &cst,
                                                AffineIfOp ifOp) {
  IntegerSet set = ifOp.getIntegerSet();
  SmallVector<Value, 4> operands(ifOp.getOperands());
  canonicalizeSetAndOperands(&set, &operands);

  FailureOr<FlatAffineValueConstraints> ifCst =
      FlatAffineValueConstraints::create(set, operands);
  if (failed(ifCst))
    return failure();

  cst.mergeAndAlignVarsWithOther(0, &*ifCst);
  cst.append(*ifCst);
  return success();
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

/// Converts temporary min/max variables of kind `kind` in `rel` to existential
/// local variables while preserving all constraints and remaining identifiers.
static void convertTempVarsToLocals(IntegerRelation &rel, VarKind kind,
                                    ArrayRef<MinMaxInfo> minMaxList) {
  for (const MinMaxInfo &info : minMaxList) {
    Identifier id(info.result);
    ArrayRef<Identifier> ids = rel.getIds(kind);
    const Identifier *it = llvm::find(ids, id);
    if (it != ids.end()) {
      unsigned pos = static_cast<unsigned>(std::distance(ids.begin(), it));
      rel.convertToLocal(kind, pos, pos + 1);
    }
  }
}

/// Expands `minMaxList` recursively starting at `idx`, splitting each min/max
/// SSA value into disjoint branches with deterministic tie-breaking and pruning
/// empty branches early.
static LogicalResult
expandMinMaxBranches(const FlatAffineValueConstraints &curCst,
                     ArrayRef<MinMaxInfo> minMaxList, unsigned idx,
                     unsigned &visitedNodes,
                     SmallVectorImpl<FlatAffineValueConstraints> &branches) {
  if (idx == minMaxList.size()) {
    if (branches.size() >= kMaxPiecewiseBranches)
      return failure();
    branches.push_back(curCst);
    return success();
  }

  const MinMaxInfo &info = minMaxList[idx];
  unsigned rPos = 0;
  if (!curCst.findVar(info.result, &rPos))
    return failure();
  AffineMap alignedMap = curCst.computeAlignedMap(info.map, info.operands);
  unsigned numResults = alignedMap.getNumResults();
  BoundType cmpType = info.isMax ? BoundType::LB : BoundType::UB;

  for (unsigned b = 0; b < numResults; ++b) {
    if (visitedNodes >= kMaxPiecewiseNodes)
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

    if (failed(expandMinMaxBranches(branchCst, minMaxList, idx + 1,
                                    visitedNodes, branches)))
      return failure();
  }
  return success();
}

/// Initializes `baseCst` with the induction variables of `ops`, registers all
/// non-min/max operands and temporary min/max dimensions, and adds the domain
/// constraints of `ops`.
static LogicalResult buildBaseConstraintsForOps(
    ArrayRef<Operation *> ops, ArrayRef<MinMaxInfo> minMaxList,
    ArrayRef<Value> extraOperands, FlatAffineValueConstraints &baseCst) {
  SmallVector<Operation *, 8> loopOps;
  size_t numDims = 0;
  for (Operation *op : ops) {
    if (AffineForOp forOp = dyn_cast<AffineForOp>(op)) {
      loopOps.push_back(forOp);
      numDims += 1;
    } else if (AffineParallelOp parallelOp = dyn_cast<AffineParallelOp>(op)) {
      loopOps.push_back(parallelOp);
      numDims += parallelOp.getNumDims();
    }
  }

  SmallVector<Value, 4> indices;
  extractInductionVars(loopOps, indices);
  baseCst = FlatAffineValueConstraints(numDims, /*numSymbols=*/0,
                                       /*numLocals=*/0, indices);
  if (!baseCst.getSpace().isUsingIds())
    baseCst.resetIds();

  DenseSet<Value> minMaxResults;
  for (const MinMaxInfo &info : minMaxList)
    minMaxResults.insert(info.result);

  for (const MinMaxInfo &info : minMaxList) {
    for (Value operand : info.operands) {
      if (baseCst.containsVar(operand) || minMaxResults.contains(operand))
        continue;
      if (failed(baseCst.addInductionVarOrTerminalSymbol(operand)))
        return failure();
    }
  }

  for (Value operand : extraOperands) {
    if (baseCst.containsVar(operand) || minMaxResults.contains(operand))
      continue;
    if (failed(addValidSymbolToCst(baseCst, operand)))
      return failure();
  }

  for (const MinMaxInfo &info : minMaxList)
    baseCst.appendDimVar(info.result);

  for (Operation *op : ops) {
    if (AffineForOp forOp = dyn_cast<AffineForOp>(op)) {
      if (failed(baseCst.addAffineForOpDomain(forOp)))
        return failure();
    } else if (AffineIfOp ifOp = dyn_cast<AffineIfOp>(op)) {
      if (failed(addAffineIfOpDomainChecked(baseCst, ifOp)))
        return failure();
    } else if (AffineParallelOp parallelOp = dyn_cast<AffineParallelOp>(op)) {
      if (failed(baseCst.addAffineParallelOpDomain(parallelOp)))
        return failure();
    }
  }
  return success();
}

/// Builds a piecewise `PresburgerRelation` for `composedMap(composedOperands)`
/// over the expanded `branches`, converting temporary min/max domain variables
/// to existential locals and aligning symbols across all disjuncts.
static LogicalResult buildAccessRelationFromBranches(
    const FlatAffineValueConstraints &baseCst,
    ArrayRef<FlatAffineValueConstraints> branches,
    ArrayRef<MinMaxInfo> minMaxList, AffineMap composedMap,
    ArrayRef<Value> composedOperands, PresburgerRelation &rel) {
  SmallVector<Value, 8> accessDims;
  SmallVector<Value, 8> accessSyms;
  DenseSet<Value> seenDims;
  DenseSet<Value> seenSyms;
  unsigned numBaseDims = baseCst.getNumDimVars();

  for (Value operand : composedOperands) {
    unsigned pos = 0;
    if (!baseCst.findVar(operand, &pos))
      return failure();
    if (pos < numBaseDims) {
      if (seenDims.insert(operand).second)
        accessDims.push_back(operand);
    } else {
      if (seenSyms.insert(operand).second)
        accessSyms.push_back(operand);
    }
  }

  AffineMap alignedAccessMap = alignAffineMapWithValues(
      composedMap, composedOperands, accessDims, accessSyms);
  SmallVector<Value, 8> alignedOperands;
  alignedOperands.reserve(accessDims.size() + accessSyms.size());
  alignedOperands.append(accessDims.begin(), accessDims.end());
  alignedOperands.append(accessSyms.begin(), accessSyms.end());
  AffineValueMap alignedAccessValueMap(alignedAccessMap, alignedOperands);

  SmallVector<IntegerRelation, 4> branchRels;
  branchRels.reserve(branches.size());
  for (const FlatAffineValueConstraints &branchCst : branches) {
    PresburgerSpace relSpace = PresburgerSpace::getRelationSpace();
    IntegerRelation branchRel(relSpace);
    if (failed(mlir::affine::getAccessRelation(alignedAccessValueMap, branchCst,
                                               branchRel)))
      return failure();
    if (!branchRel.getSpace().isUsingIds())
      branchRel.resetIds();
    convertTempVarsToLocals(branchRel, VarKind::Domain, minMaxList);
    if (!branchRel.isIntegerEmpty())
      branchRels.push_back(std::move(branchRel));
  }

  if (branchRels.empty()) {
    IntegerRelation spaceRel = baseCst;
    if (!spaceRel.getSpace().isUsingIds())
      spaceRel.resetIds();
    convertTempVarsToLocals(spaceRel, VarKind::SetDim, minMaxList);
    if (unsigned numRealDims = spaceRel.getNumVarKind(VarKind::SetDim))
      spaceRel.convertVarKind(VarKind::SetDim, 0, numRealDims, VarKind::Domain);
    if (unsigned numRange = composedMap.getNumResults())
      spaceRel.appendVar(VarKind::Range, numRange);
    rel = PresburgerRelation::getEmpty(spaceRel.getSpaceWithoutLocals());
    return success();
  }

  for (unsigned i = 1, e = branchRels.size(); i < e; ++i)
    branchRels[0].mergeAndAlignSymbols(branchRels[i]);
  for (unsigned i = 1, e = branchRels.size(); i < e; ++i)
    branchRels[0].mergeAndAlignSymbols(branchRels[i]);

  PresburgerRelation result(branchRels[0]);
  for (unsigned i = 1, e = branchRels.size(); i < e; ++i)
    result.unionInPlace(branchRels[i]);
  rel = std::move(result);
  return success();
}

/// Builds a `PresburgerSet` representing the iteration domain of `ops`,
/// falling back to piecewise min/max expansion when single-polyhedron analysis
/// cannot represent non-convex bounds.
LogicalResult mlir::affine::getIndexSet(MutableArrayRef<Operation *> ops,
                                        PresburgerSet &domain) {
  FlatAffineValueConstraints singleDomain;
  if (succeeded(getIndexSet(ops, &singleDomain))) {
    if (!singleDomain.getSpace().isUsingIds())
      singleDomain.resetIds();
    domain = singleDomain.isIntegerEmpty()
                 ? PresburgerSet::getEmpty(singleDomain.getSpaceWithoutLocals())
                 : PresburgerSet(singleDomain);
    return success();
  }

  if (failed(validatePiecewiseOps(ops)))
    return failure();

  FlatAffineValueConstraints emptyCst;
  DenseSet<Value> visited;
  SmallVector<MinMaxInfo, 4> minMaxList;
  if (failed(
          collectMinMaxOpsFromAffineOps(ops, emptyCst, visited, minMaxList)) ||
      minMaxList.empty())
    return failure();

  FlatAffineValueConstraints baseCst;
  if (failed(buildBaseConstraintsForOps(ops, minMaxList, /*extraOperands=*/{},
                                        baseCst)))
    return failure();

  SmallVector<FlatAffineValueConstraints, 4> branches;
  if (!baseCst.isIntegerEmpty()) {
    unsigned visitedNodes = 0;
    if (failed(expandMinMaxBranches(baseCst, minMaxList, /*idx=*/0,
                                    visitedNodes, branches)))
      return failure();
  }

  SmallVector<IntegerPolyhedron, 4> branchSets;
  branchSets.reserve(branches.size());
  for (FlatAffineValueConstraints &branchCst : branches) {
    IntegerPolyhedron poly = std::move(branchCst);
    if (!poly.getSpace().isUsingIds())
      poly.resetIds();
    convertTempVarsToLocals(poly, VarKind::SetDim, minMaxList);
    if (!poly.isIntegerEmpty())
      branchSets.push_back(std::move(poly));
  }

  if (branchSets.empty()) {
    IntegerPolyhedron spaceCst = baseCst;
    if (!spaceCst.getSpace().isUsingIds())
      spaceCst.resetIds();
    convertTempVarsToLocals(spaceCst, VarKind::SetDim, minMaxList);
    domain = PresburgerSet::getEmpty(spaceCst.getSpaceWithoutLocals());
    return success();
  }

  for (unsigned i = 1, e = branchSets.size(); i < e; ++i)
    branchSets[0].mergeAndAlignSymbols(branchSets[i]);
  for (unsigned i = 1, e = branchSets.size(); i < e; ++i)
    branchSets[0].mergeAndAlignSymbols(branchSets[i]);

  PresburgerSet result(branchSets[0]);
  for (unsigned i = 1, e = branchSets.size(); i < e; ++i)
    result.unionInPlace(branchSets[i]);
  domain = std::move(result);
  return success();
}

/// Builds a `PresburgerRelation` for `accessValueMap` over `domain`, falling
/// back to piecewise min/max expansion when `accessValueMap` depends on
/// IV-dependent affine.min/affine.max operations.
LogicalResult
mlir::affine::getAccessRelation(const AffineValueMap &accessValueMap,
                                const FlatAffineValueConstraints &domain,
                                PresburgerRelation &rel) {
  PresburgerSpace space = PresburgerSpace::getRelationSpace();
  IntegerRelation singleRel(space);
  if (succeeded(getAccessRelation(accessValueMap, domain, singleRel))) {
    if (!singleRel.getSpace().isUsingIds())
      singleRel.resetIds();
    rel = singleRel.isIntegerEmpty()
              ? PresburgerRelation::getEmpty(singleRel.getSpaceWithoutLocals())
              : PresburgerRelation(singleRel);
    return success();
  }

  AffineMap composedMap = accessValueMap.getAffineMap();
  SmallVector<Value, 8> composedOperands(accessValueMap.getOperands().begin(),
                                         accessValueMap.getOperands().end());
  composeAndSimplifyMap(composedMap, composedOperands);

  DenseSet<Value> visited;
  SmallVector<MinMaxInfo, 4> minMaxList;
  for (Value operand : composedOperands) {
    if (failed(collectMinMaxOps(operand, domain, visited, minMaxList,
                                /*depth=*/0)))
      return failure();
  }
  if (minMaxList.empty())
    return failure();

  FlatAffineValueConstraints baseCst = domain;
  if (!baseCst.getSpace().isUsingIds())
    baseCst.resetIds();

  DenseSet<Value> minMaxResults;
  for (const MinMaxInfo &info : minMaxList)
    minMaxResults.insert(info.result);

  for (const MinMaxInfo &info : minMaxList) {
    for (Value operand : info.operands) {
      if (baseCst.containsVar(operand) || minMaxResults.contains(operand))
        continue;
      if (failed(addValidSymbolToCst(baseCst, operand)))
        return failure();
    }
  }

  for (Value operand : composedOperands) {
    if (baseCst.containsVar(operand) || minMaxResults.contains(operand))
      continue;
    if (failed(addValidSymbolToCst(baseCst, operand)))
      return failure();
  }

  for (const MinMaxInfo &info : minMaxList)
    baseCst.appendDimVar(info.result);

  SmallVector<FlatAffineValueConstraints, 4> branches;
  if (!baseCst.isIntegerEmpty()) {
    unsigned visitedNodes = 0;
    if (failed(expandMinMaxBranches(baseCst, minMaxList, /*idx=*/0,
                                    visitedNodes, branches)))
      return failure();
  }

  return buildAccessRelationFromBranches(baseCst, branches, minMaxList,
                                         composedMap, composedOperands, rel);
}

/// Builds a `PresburgerRelation` for this `MemRefAccess`, expanding any shared
/// IV-dependent affine.min/affine.max operations across enclosing loops and
/// access indices in a single unified pass.
LogicalResult MemRefAccess::getAccessRelation(PresburgerRelation &rel) const {
  PresburgerSpace space = PresburgerSpace::getRelationSpace();
  IntegerRelation singleRel(space);
  if (succeeded(getAccessRelation(singleRel))) {
    if (!singleRel.getSpace().isUsingIds())
      singleRel.resetIds();
    rel = singleRel.isIntegerEmpty()
              ? PresburgerRelation::getEmpty(singleRel.getSpaceWithoutLocals())
              : PresburgerRelation(singleRel);
    return success();
  }

  SmallVector<Operation *, 4> ops;
  getEnclosingAffineOps(*opInst, &ops);
  if (failed(validatePiecewiseOps(ops, opInst)))
    return failure();

  AffineValueMap accessValueMap;
  getAccessMap(&accessValueMap);
  AffineMap composedMap = accessValueMap.getAffineMap();
  SmallVector<Value, 8> composedOperands(accessValueMap.getOperands().begin(),
                                         accessValueMap.getOperands().end());

  FlatAffineValueConstraints emptyCst;
  DenseSet<Value> visited;
  SmallVector<MinMaxInfo, 4> minMaxList;
  if (failed(collectMinMaxOpsFromAffineOps(ops, emptyCst, visited, minMaxList)))
    return failure();
  for (Value operand : composedOperands) {
    if (failed(collectMinMaxOps(operand, emptyCst, visited, minMaxList,
                                /*depth=*/0)))
      return failure();
  }
  if (minMaxList.empty())
    return failure();

  FlatAffineValueConstraints baseCst;
  if (failed(buildBaseConstraintsForOps(ops, minMaxList, composedOperands,
                                        baseCst)))
    return failure();

  SmallVector<FlatAffineValueConstraints, 4> branches;
  if (!baseCst.isIntegerEmpty()) {
    unsigned visitedNodes = 0;
    if (failed(expandMinMaxBranches(baseCst, minMaxList, /*idx=*/0,
                                    visitedNodes, branches)))
      return failure();
  }

  return buildAccessRelationFromBranches(baseCst, branches, minMaxList,
                                         composedMap, composedOperands, rel);
}
