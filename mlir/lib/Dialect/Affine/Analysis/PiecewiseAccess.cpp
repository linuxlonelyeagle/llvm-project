//===- PiecewiseAccess.cpp - Piecewise affine domain/access analysis ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements piecewise PresburgerSet / PresburgerRelation builders
// for affine loop nests and memref accesses on top of AffineValueAnalysis.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Analysis/Presburger/PresburgerRelation.h"
#include "mlir/Analysis/Presburger/PresburgerSpace.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/Dialect/Affine/Analysis/AffineValueAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
#include "llvm/ADT/SmallVector.h"
#include <utility>

using namespace mlir;
using namespace mlir::affine;
using namespace mlir::presburger;

/// Retains IV and symbol identifiers even when no disjunct survives.
/// IntegerRelation::getSpaceWithoutLocals only preserves variable counts.
static PresburgerSpace getVisibleSpace(const IntegerRelation &rel) {
  return rel.getSpace().getSpaceWithoutLocals();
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
                 ? PresburgerSet::getEmpty(getVisibleSpace(singleDomain))
                 : PresburgerSet(singleDomain);
    return success();
  }

  FailureOr<AffineValueAnalysis> analysis =
      AffineValueAnalysis::createForOps(ops);
  if (failed(analysis))
    return failure();

  // Fail conservatively if no min/max definition was needed, since
  // single-domain analysis failed for another reason.
  if (analysis->getNumMinMaxDefs() == 0)
    return failure();

  return analysis->buildDomainSet(domain);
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
              ? PresburgerRelation::getEmpty(getVisibleSpace(singleRel))
              : PresburgerRelation(singleRel);
    return success();
  }

  AffineValueAnalysis analysis(domain);
  PresburgerRelation candidate = PresburgerRelation::getEmpty(space);
  if (failed(analysis.buildAccessRelation(accessValueMap, candidate)))
    return failure();

  // Fail conservatively if no min/max definition was registered, since
  // single-relation analysis failed for another reason.
  if (analysis.getNumMinMaxDefs() == 0)
    return failure();

  rel = std::move(candidate);
  return success();
}

/// Builds a `PresburgerRelation` for this `MemRefAccess`, reusing a single
/// convex domain when possible and expanding only additional needed min/max
/// definitions through a shared AffineValueAnalysis instance.
LogicalResult MemRefAccess::getAccessRelation(PresburgerRelation &rel) const {
  PresburgerSpace space = PresburgerSpace::getRelationSpace();
  IntegerRelation singleRel(space);
  if (succeeded(getAccessRelation(singleRel))) {
    if (!singleRel.getSpace().isUsingIds())
      singleRel.resetIds();
    rel = singleRel.isIntegerEmpty()
              ? PresburgerRelation::getEmpty(getVisibleSpace(singleRel))
              : PresburgerRelation(singleRel);
    return success();
  }

  SmallVector<Operation *, 4> ops;
  getEnclosingAffineOps(*opInst, &ops);
  FailureOr<AffineValueAnalysis> analysis =
      AffineValueAnalysis::createForOps(ops, opInst);
  if (failed(analysis))
    return failure();

  AffineValueMap accessValueMap;
  getAccessMap(&accessValueMap);
  PresburgerRelation candidate = PresburgerRelation::getEmpty(space);
  if (failed(analysis->buildAccessRelation(accessValueMap, candidate)))
    return failure();

  // Fail conservatively if no min/max definition was registered, since
  // single-relation analysis failed for another reason.
  if (analysis->getNumMinMaxDefs() == 0)
    return failure();

  rel = std::move(candidate);
  return success();
}
