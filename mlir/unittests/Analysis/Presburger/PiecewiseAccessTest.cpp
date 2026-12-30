//===- PiecewiseAccessTest.cpp - Tests for piecewise affine analysis ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/Presburger/PresburgerRelation.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/Dialect/Affine/Analysis/AffineValueAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/STLExtras.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <utility>

using namespace mlir;
using namespace mlir::presburger;

namespace {
/// Parses `mlirStr` into a top-level module (AffineScope) with the Affine
/// dialect loaded and unregistered test operations enabled.
OwningOpRef<ModuleOp> parseAffineModule(MLIRContext &context,
                                        StringRef mlirStr) {
  context.getOrLoadDialect<affine::AffineDialect>();
  context.allowUnregisteredDialects();
  return parseSourceString<ModuleOp>(mlirStr, &context);
}

/// Collects `affine.for` ops and `affine.load`/`affine.store` ops in pre-order.
void collectLoopsAndAccesses(ModuleOp module,
                             SmallVectorImpl<Operation *> &loops,
                             SmallVectorImpl<Operation *> &memOps) {
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<affine::AffineForOp>(op))
      loops.push_back(op);
    else if (isa<affine::AffineLoadOp, affine::AffineStoreOp>(op))
      memOps.push_back(op);
  });
}

/// Collects loop induction variables from `loops` in order.
SmallVector<Value, 4> getLoopIVs(ArrayRef<Operation *> loops) {
  SmallVector<Value, 4> ivs;
  ivs.reserve(loops.size());
  for (Operation *op : loops)
    ivs.push_back(cast<affine::AffineForOp>(op).getInductionVar());
  return ivs;
}

/// Collects the single-result top-level ops in `module` matching `opName`.
SmallVector<Value, 4> collectTopLevelValues(ModuleOp module, StringRef opName) {
  SmallVector<Value, 4> vals;
  for (Operation &op : *module.getBody()) {
    if (op.getName().getStringRef() == opName && op.getNumResults() == 1)
      vals.push_back(op.getResult(0));
  }
  return vals;
}

/// Verifies identifier order for `dimKind`, verifies every disjunct is aligned
/// with `rel`'s top-level space, and fills symbol coordinates in `point` using
/// `symBindings`.
void verifyIdsAndBindSymbols(const PresburgerRelation &rel, VarKind dimKind,
                             ArrayRef<Value> expectedDims,
                             ArrayRef<std::pair<Value, int64_t>> symBindings,
                             SmallVectorImpl<int64_t> &point) {
  const PresburgerSpace &space = rel.getSpace();
  ASSERT_TRUE(space.isUsingIds());
  ASSERT_EQ(space.getNumVarKind(dimKind), expectedDims.size());
  for (unsigned i = 0, e = expectedDims.size(); i < e; ++i)
    EXPECT_EQ(space.getId(dimKind, i), Identifier(expectedDims[i]));

  ASSERT_EQ(space.getNumSymbolVars(), symBindings.size());
  point.assign(space.getNumDimAndSymbolVars(), 0);
  unsigned symOffset = space.getVarKindOffset(VarKind::Symbol);
  for (const std::pair<Value, int64_t> &binding : symBindings) {
    bool found = false;
    for (unsigned s = 0, e = space.getNumSymbolVars(); s < e; ++s) {
      if (space.getId(VarKind::Symbol, s) == Identifier(binding.first)) {
        point[symOffset + s] = binding.second;
        found = true;
        break;
      }
    }
    ASSERT_TRUE(found) << "expected symbol identifier not found in space";
  }

  // Anonymous range identifiers compare unequal even to themselves.
  for (const IntegerRelation &disjunct : rel.getAllDisjuncts()) {
    const PresburgerSpace &branch = disjunct.getSpace();
    ASSERT_TRUE(branch.isUsingIds());
    for (VarKind kind : {VarKind::Domain, VarKind::Range, VarKind::Symbol}) {
      ASSERT_EQ(branch.getNumVarKind(kind), space.getNumVarKind(kind));
      for (unsigned i = 0, e = space.getNumVarKind(kind); i < e; ++i) {
        Identifier topId = space.getId(kind, i);
        Identifier disjId = branch.getId(kind, i);
        EXPECT_EQ(disjId.hasValue(), topId.hasValue());
        if (topId.hasValue()) {
          EXPECT_EQ(disjId, topId);
        }
      }
    }
  }
}

/// Verifies a 1D-domain, 1D-range access relation against `expected(i, a)`
/// over `iRange` x `aRange`.
void expectAccess1Dx1D(const PresburgerRelation &rel, Value iv,
                       std::pair<int64_t, int64_t> iRange,
                       std::pair<int64_t, int64_t> aRange,
                       llvm::function_ref<bool(int64_t, int64_t)> expected,
                       ArrayRef<std::pair<Value, int64_t>> symBindings = {}) {
  ASSERT_EQ(rel.getNumDomainVars(), 1u);
  ASSERT_EQ(rel.getNumRangeVars(), 1u);
  SmallVector<int64_t, 6> pt;
  verifyIdsAndBindSymbols(rel, VarKind::Domain, {iv}, symBindings, pt);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  for (int64_t i = iRange.first, endI = iRange.second; i <= endI; ++i) {
    pt[0] = i;
    for (int64_t a = aRange.first, endA = aRange.second; a <= endA; ++a) {
      pt[1] = a;
      EXPECT_EQ(rel.containsPoint(pt), expected(i, a))
          << "mismatch at (i=" << i << " -> a=" << a << ")";
    }
  }
}

/// Verifies a 2D-domain, 2D-range access relation against
/// `expected(i, j, a0, a1)` over the given boxes.
void expectAccess2Dx2D(
    const PresburgerRelation &rel, ArrayRef<Value> ivs,
    std::pair<int64_t, int64_t> iRange, std::pair<int64_t, int64_t> jRange,
    std::pair<int64_t, int64_t> a0Range, std::pair<int64_t, int64_t> a1Range,
    llvm::function_ref<bool(int64_t, int64_t, int64_t, int64_t)> expected,
    ArrayRef<std::pair<Value, int64_t>> symBindings = {}) {
  ASSERT_EQ(rel.getNumDomainVars(), 2u);
  ASSERT_EQ(rel.getNumRangeVars(), 2u);
  SmallVector<int64_t, 8> pt;
  verifyIdsAndBindSymbols(rel, VarKind::Domain, ivs, symBindings, pt);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  for (int64_t i = iRange.first, endI = iRange.second; i <= endI; ++i) {
    pt[0] = i;
    for (int64_t j = jRange.first, endJ = jRange.second; j <= endJ; ++j) {
      pt[1] = j;
      for (int64_t a0 = a0Range.first, endA0 = a0Range.second; a0 <= endA0;
           ++a0) {
        pt[2] = a0;
        for (int64_t a1 = a1Range.first, endA1 = a1Range.second; a1 <= endA1;
             ++a1) {
          pt[3] = a1;
          EXPECT_EQ(rel.containsPoint(pt), expected(i, j, a0, a1))
              << "mismatch at (" << i << ", " << j << " -> " << a0 << ", " << a1
              << ")";
        }
      }
    }
  }
}

/// Builds a piecewise access relation through both `MemRefAccess` and the
/// explicit `(AffineValueMap, FlatAffineValueConstraints)` overload.
void buildBothAccessRelations(Operation *memOp,
                              MutableArrayRef<Operation *> loops,
                              PresburgerRelation &fromAccess,
                              PresburgerRelation &fromMap) {
  affine::MemRefAccess access(memOp);
  ASSERT_TRUE(succeeded(access.getAccessRelation(fromAccess)));

  affine::FlatAffineValueConstraints flatDomain;
  ASSERT_TRUE(succeeded(affine::getIndexSet(loops, &flatDomain)));
  affine::AffineValueMap accessMap;
  access.getAccessMap(&accessMap);
  ASSERT_TRUE(
      succeeded(affine::getAccessRelation(accessMap, flatDomain, fromMap)));
}

TEST(PiecewiseAccessTest, NormalConvexPath) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<8x8xf32>
    %val = "test.val"() : () -> f32
    affine.for %i = 0 to 4 {
      affine.for %j = 0 to 3 {
        affine.store %val, %A[%i + %j, %i] : memref<8x8xf32>
        %v = affine.load %A[%i + %j + 1, %i] : memref<8x8xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);

  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 2u);
  ASSERT_EQ(memOps.size(), 2u);
  SmallVector<Value, 4> ivs = getLoopIVs(loops);

  PresburgerSet domain =
      PresburgerSet::getEmpty(PresburgerSpace::getSetSpace());
  ASSERT_TRUE(succeeded(affine::getIndexSet(loops, domain)));
  ASSERT_EQ(domain.getNumDomainVars(), 0u);
  ASSERT_EQ(domain.getNumRangeVars(), 2u);
  SmallVector<int64_t, 4> domPt;
  verifyIdsAndBindSymbols(domain, VarKind::SetDim, ivs, {}, domPt);
  for (int64_t i = -1; i <= 4; ++i) {
    domPt[0] = i;
    for (int64_t j = -1; j <= 3; ++j) {
      domPt[1] = j;
      EXPECT_EQ(domain.containsPoint(domPt), i >= 0 && i < 4 && j >= 0 && j < 3)
          << "domain mismatch at (" << i << ", " << j << ")";
    }
  }

  PresburgerRelation storeRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  PresburgerRelation storeFromMap =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  buildBothAccessRelations(memOps[0], loops, storeRel, storeFromMap);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  auto expectedStore = [](int64_t i, int64_t j, int64_t a0, int64_t a1) {
    return i >= 0 && i < 4 && j >= 0 && j < 3 && a0 == i + j && a1 == i;
  };
  expectAccess2Dx2D(storeRel, ivs, {-1, 4}, {-1, 3}, {0, 6}, {0, 4},
                    expectedStore);
  expectAccess2Dx2D(storeFromMap, ivs, {-1, 4}, {-1, 3}, {0, 6}, {0, 4},
                    expectedStore);

  PresburgerRelation loadRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(
      succeeded(affine::MemRefAccess(memOps[1]).getAccessRelation(loadRel)));

  // Store A[i + j, i] vs load A[i + j + 1, i]:
  // Carried at loopDepth = 1 (i < i') is impossible since a1 == i == i'.
  EXPECT_TRUE(affine::noDependence(
      affine::checkAccessDependence(storeRel, loadRel, /*loopDepth=*/1)));
  // Carried at loopDepth = 2 (i == i', j < j'): i + j == i' + j' + 1 implies
  // j - j' == 1, impossible when j < j'. Reverse (load -> store) has j' - j
  // = 1.
  SmallVector<affine::DependenceComponent, 2> depComps;
  affine::DependenceResult res = affine::checkAccessDependence(
      loadRel, storeRel, /*loopDepth=*/2, nullptr, &depComps);
  EXPECT_TRUE(affine::hasDependence(res));
  ASSERT_EQ(depComps.size(), 2u);
  EXPECT_EQ(depComps[0].lb, 0);
  EXPECT_EQ(depComps[0].ub, 0);
  EXPECT_EQ(depComps[1].lb, 1);
  EXPECT_EQ(depComps[1].ub, 1);
}

TEST(PiecewiseAccessTest, MaxSubscriptAndCrossBranchDependence) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<16xf32>
    %val = "test.val"() : () -> f32
    affine.for %i = 0 to 7 {
      %x = affine.max affine_map<(d0) -> (d0, 6 - d0)>(%i)
      affine.store %val, %A[%x] : memref<16xf32>
      %v0 = affine.load %A[%x] : memref<16xf32>
      %v1 = affine.load %A[2] : memref<16xf32>
    }
  )mlir");
  ASSERT_TRUE(module);

  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 1u);
  ASSERT_EQ(memOps.size(), 3u);
  Value iv = getLoopIVs(loops)[0];

  PresburgerRelation storeRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  PresburgerRelation storeFromMap =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  buildBothAccessRelations(memOps[0], loops, storeRel, storeFromMap);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  auto expected = [](int64_t i, int64_t a) {
    return i >= 0 && i < 7 && a == std::max<int64_t>(i, 6 - i);
  };
  expectAccess1Dx1D(storeRel, iv, {-1, 7}, {-1, 8}, expected);
  expectAccess1Dx1D(storeFromMap, iv, {-1, 7}, {-1, 8}, expected);

  PresburgerRelation loadSelfRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  PresburgerRelation loadDisjointRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(succeeded(
      affine::MemRefAccess(memOps[1]).getAccessRelation(loadSelfRel)));
  ASSERT_TRUE(succeeded(
      affine::MemRefAccess(memOps[2]).getAccessRelation(loadDisjointRel)));

  // Cross-branch collisions at (0, 6), (1, 5), (2, 4) -> distance in [2, 6].
  SmallVector<affine::DependenceComponent, 2> depComps;
  affine::DependenceResult res = affine::checkAccessDependence(
      storeRel, loadSelfRel, /*loopDepth=*/1, nullptr, &depComps);
  EXPECT_TRUE(affine::hasDependence(res));
  ASSERT_EQ(depComps.size(), 1u);
  EXPECT_EQ(depComps[0].lb, 2);
  EXPECT_EQ(depComps[0].ub, 6);

  // max(i, 6 - i) >= 3 for all i, so A[2] has no dependence with A[max(i,6-i)].
  EXPECT_TRUE(affine::noDependence(affine::checkAccessDependence(
      storeRel, loadDisjointRel, /*loopDepth=*/1)));
}

TEST(PiecewiseAccessTest, RepeatedSSASubscriptAndNestedMinMax) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<8x8xf32>
    %B = "test.memref"() : () -> memref<16xf32>
    affine.for %i = 0 to 7 {
      %x = affine.max affine_map<(d0) -> (d0, 6 - d0)>(%i)
      %v0 = affine.load %A[%x, %x] : memref<8x8xf32>
      %m = affine.max affine_map<(d0) -> (d0, 4 - d0)>(%i)
      %n = affine.min affine_map<(d0) -> (d0, 3)>(%m)
      %idx = affine.apply affine_map<(d0) -> (5 - d0)>(%n)
      %v1 = affine.load %B[%idx] : memref<16xf32>
    }
  )mlir");
  ASSERT_TRUE(module);

  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 1u);
  ASSERT_EQ(memOps.size(), 2u);
  Value iv = getLoopIVs(loops)[0];

  // A[%x, %x]: repeated SSA value must pick the same branch in both dimensions.
  PresburgerRelation repeatedRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(succeeded(
      affine::MemRefAccess(memOps[0]).getAccessRelation(repeatedRel)));
  ASSERT_EQ(repeatedRel.getNumDomainVars(), 1u);
  ASSERT_EQ(repeatedRel.getNumRangeVars(), 2u);
  SmallVector<int64_t, 4> pt;
  verifyIdsAndBindSymbols(repeatedRel, VarKind::Domain, {iv}, {}, pt);
  for (int64_t i = 0; i <= 6; ++i) {
    pt[0] = i;
    int64_t xVal = std::max<int64_t>(i, 6 - i);
    for (int64_t a0 = 0; a0 <= 7; ++a0) {
      pt[1] = a0;
      for (int64_t a1 = 0; a1 <= 7; ++a1) {
        pt[2] = a1;
        EXPECT_EQ(repeatedRel.containsPoint(pt), a0 == xVal && a1 == xVal)
            << "mismatch at (i=" << i << " -> " << a0 << ", " << a1 << ")";
      }
    }
  }
  // Explicitly reject mixed-branch pairs for i = 1 (x = max(1, 5) = 5).
  EXPECT_FALSE(repeatedRel.containsPoint(ArrayRef<int64_t>({1, 5, 1})));
  EXPECT_FALSE(repeatedRel.containsPoint(ArrayRef<int64_t>({1, 1, 5})));

  // Nested min(max(i, 4 - i), 3) composed with affine.apply (5 - d0).
  PresburgerRelation nestedRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(
      succeeded(affine::MemRefAccess(memOps[1]).getAccessRelation(nestedRel)));
  expectAccess1Dx1D(nestedRel, iv, {-1, 7}, {0, 7}, [](int64_t i, int64_t a) {
    if (i < 0 || i >= 7)
      return false;
    int64_t m = std::max<int64_t>(i, 4 - i);
    int64_t n = std::min<int64_t>(m, 3);
    return a == 5 - n;
  });
}

TEST(PiecewiseAccessTest, MultiDimIndependentMinMax) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<8x8xf32>
    affine.for %i = 0 to 5 {
      affine.for %j = 0 to 8 {
        %x = affine.max affine_map<(d0) -> (d0, 2)>(%i)
        %y = affine.min affine_map<(d0) -> (5, d0)>(%j)
        %v = affine.load %A[%x, %y] : memref<8x8xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);

  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 2u);
  ASSERT_EQ(memOps.size(), 1u);
  SmallVector<Value, 4> ivs = getLoopIVs(loops);

  PresburgerRelation fromAccess =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  PresburgerRelation fromMap =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  buildBothAccessRelations(memOps[0], loops, fromAccess, fromMap);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  auto expected = [](int64_t i, int64_t j, int64_t a0, int64_t a1) {
    return i >= 0 && i < 5 && j >= 0 && j < 8 &&
           a0 == std::max<int64_t>(i, 2) && a1 == std::min<int64_t>(5, j);
  };
  expectAccess2Dx2D(fromAccess, ivs, {0, 4}, {0, 7}, {0, 6}, {0, 7}, expected);
  expectAccess2Dx2D(fromMap, ivs, {0, 4}, {0, 7}, {0, 6}, {0, 7}, expected);
}

TEST(PiecewiseAccessTest, DifferentSymbolsAndLocalFloorDiv) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<32xf32>
    %val = "test.val"() : () -> f32
    %M = "test.sym"() : () -> index
    %N = "test.sym"() : () -> index
    affine.for %i = 0 to 6 {
      %x = affine.max affine_map<(d0)[s0] -> (d0 floordiv 2, s0)>(%i)[%M]
      affine.store %val, %A[%x] : memref<32xf32>
      %y = affine.min affine_map<(d0)[s0] -> (d0, s0)>(%i)[%N]
      %v0 = affine.load %A[%y] : memref<32xf32>
      %p0 = affine.apply affine_map<(d0)[s0, s1] -> (2 * d0 + s0 + s1)>(%i)[%M, %N]
      affine.store %val, %A[%p0] : memref<32xf32>
      %p1 = affine.apply affine_map<(d0)[s0, s1] -> (2 * d0 + s0 + s1 + 1)>(%i)[%N, %M]
      %v1 = affine.load %A[%p1] : memref<32xf32>
    }
  )mlir");
  ASSERT_TRUE(module);

  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 1u);
  ASSERT_EQ(memOps.size(), 4u);
  Value iv = getLoopIVs(loops)[0];
  SmallVector<Value, 4> syms = collectTopLevelValues(*module, "test.sym");
  ASSERT_EQ(syms.size(), 2u);
  Value symM = syms[0];
  Value symN = syms[1];

  // Check A[max(i floordiv 2, M)] with local floorDiv and symbol M.
  PresburgerRelation floorDivRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(succeeded(
      affine::MemRefAccess(memOps[0]).getAccessRelation(floorDivRel)));
  for (int64_t mVal : {1, 2}) {
    expectAccess1Dx1D(floorDivRel, iv, {-1, 6}, {-1, 5},
                      [mVal](int64_t i, int64_t a) {
                        return i >= 0 && i < 6 &&
                               a == std::max<int64_t>(i / 2, mVal);
                      },
                      {{symM, mVal}});
  }

  // Dependence between accesses with distinct symbol sets (%M vs %N).
  PresburgerRelation minSymRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(
      succeeded(affine::MemRefAccess(memOps[1]).getAccessRelation(minSymRel)));
  expectAccess1Dx1D(minSymRel, iv, {-1, 6}, {-1, 6},
                    [](int64_t i, int64_t a) {
                      return i >= 0 && i < 6 && a == std::min<int64_t>(i, 3);
                    },
                    {{symN, 3}});
  EXPECT_TRUE(affine::hasDependence(
      affine::checkAccessDependence(floorDivRel, minSymRel, /*loopDepth=*/1)));

  // Reversed symbol order [M, N] vs [N, M] with differing parity must prove
  // NoDependence once symbols are aligned by Identifier.
  PresburgerRelation evenRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  PresburgerRelation oddRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(
      succeeded(affine::MemRefAccess(memOps[2]).getAccessRelation(evenRel)));
  ASSERT_TRUE(
      succeeded(affine::MemRefAccess(memOps[3]).getAccessRelation(oddRel)));
  EXPECT_TRUE(affine::noDependence(
      affine::checkAccessDependence(evenRel, oddRel, /*loopDepth=*/1)));
}

TEST(PiecewiseAccessTest, NonConvexLoopDomain) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<4x4xf32>
    affine.for %t = 0 to 3 {
      %ub = affine.max affine_map<(d0) -> (1 - d0, d0 - 1)>(%t)
      affine.for %j = 0 to affine_map<(d0) -> (d0)>(%ub) {
        %v = affine.load %A[%t, %j] : memref<4x4xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);

  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 2u);
  ASSERT_EQ(memOps.size(), 1u);
  SmallVector<Value, 4> ivs = getLoopIVs(loops);

  // The failed upper bound must not leave the lower bound on %j behind.
  affine::FlatAffineValueConstraints flat;
  flat.appendDimVar(ivs);
  ASSERT_TRUE(succeeded(affine::addAffineLoopDomain(flat, loops.front())));
  affine::FlatAffineValueConstraints outer = flat;
  EXPECT_TRUE(failed(affine::addAffineLoopDomain(flat, loops.back())));
  EXPECT_TRUE(flat.isObviouslyEqual(outer));

  PresburgerSet domain =
      PresburgerSet::getEmpty(PresburgerSpace::getSetSpace());
  ASSERT_TRUE(succeeded(affine::getIndexSet(loops, domain)));
  ASSERT_EQ(domain.getNumDomainVars(), 0u);
  ASSERT_EQ(domain.getNumRangeVars(), 2u);
  SmallVector<int64_t, 4> domPt;
  verifyIdsAndBindSymbols(domain, VarKind::SetDim, ivs, {}, domPt);

  // 0 <= t < 3, 0 <= j < max(1 - t, t - 1) contains only (0, 0) and (2, 0).
  for (int64_t t = -1; t <= 3; ++t) {
    domPt[0] = t;
    for (int64_t j = -1; j <= 2; ++j) {
      domPt[1] = j;
      bool inDomain = (t == 0 && j == 0) || (t == 2 && j == 0);
      EXPECT_EQ(domain.containsPoint(domPt), inDomain)
          << "domain mismatch at (" << t << ", " << j << ")";
    }
  }
  EXPECT_TRUE(domain.containsPoint(ArrayRef<int64_t>({0, 0})));
  EXPECT_TRUE(domain.containsPoint(ArrayRef<int64_t>({2, 0})));
  EXPECT_FALSE(domain.containsPoint(ArrayRef<int64_t>({1, 0})));

  // Access inside the non-convex loop nest must inherit the exact same domain.
  PresburgerRelation accessRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(
      succeeded(affine::MemRefAccess(memOps[0]).getAccessRelation(accessRel)));
  expectAccess2Dx2D(accessRel, ivs, {0, 2}, {0, 1}, {0, 2}, {0, 1},
                    [](int64_t t, int64_t j, int64_t a0, int64_t a1) {
                      return ((t == 0 && j == 0) || (t == 2 && j == 0)) &&
                             a0 == t && a1 == j;
                    });
}

TEST(PiecewiseAccessTest, AffineIfMinWithApply) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<16xf32>
    %N = "test.sym"() : () -> index
    affine.for %i = 0 to 6 {
      %m = affine.min affine_map<(d0)[s0] -> (d0, s0)>(%i)[%N]
      %next = affine.apply affine_map<(d0) -> (d0 + 1)>(%i)
      %prev = affine.apply affine_map<(d0) -> (d0 - 1)>(%i)
      affine.if affine_set<(d0, d1) : (d0 - d1 >= 0)>(%m, %next) {
        %x = affine.load %A[%m] : memref<16xf32>
      }
      affine.if affine_set<(d0, d1) : (d0 - d1 >= 0)>(%m, %prev) {
        %y = affine.load %A[%m] : memref<16xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 1u);
  ASSERT_EQ(memOps.size(), 2u);
  Value iv = getLoopIVs(loops)[0];
  SmallVector<Value, 4> syms = collectTopLevelValues(*module, "test.sym");
  ASSERT_EQ(syms.size(), 1u);

  // min(i, N) >= i + 1 is impossible. Both paths must preserve the IV and
  // symbol even when no branch survives.
  for (Operation *op : memOps) {
    int64_t offset = op == memOps.front() ? 1 : -1;
    SmallVector<Operation *, 4> enclosing;
    affine::getEnclosingAffineOps(*op, &enclosing);
    affine::FlatAffineValueConstraints flat;
    EXPECT_TRUE(failed(affine::getIndexSet(enclosing, &flat)));
    affine::MemRefAccess access(op);
    IntegerRelation single(PresburgerSpace::getRelationSpace());
    EXPECT_TRUE(failed(access.getAccessRelation(single)));

    PresburgerSet domain =
        PresburgerSet::getEmpty(PresburgerSpace::getSetSpace());
    ASSERT_TRUE(succeeded(affine::getIndexSet(enclosing, domain)));
    PresburgerRelation rel =
        PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
    ASSERT_TRUE(succeeded(access.getAccessRelation(rel)));
    EXPECT_EQ(domain.isIntegerEmpty(), offset == 1);
    EXPECT_EQ(rel.isIntegerEmpty(), offset == 1);
    for (int64_t n : {0, 2, 5}) {
      SmallVector<int64_t, 4> point;
      verifyIdsAndBindSymbols(domain, VarKind::SetDim, {iv}, {{syms[0], n}},
                              point);
      ASSERT_FALSE(::testing::Test::HasFatalFailure());
      auto inDomain = [n, offset](int64_t i) {
        return 0 <= i && i < 6 && std::min(i, n) >= i + offset;
      };
      for (int64_t i = -1; i <= 6; ++i) {
        point[0] = i;
        EXPECT_EQ(domain.containsPoint(point), inDomain(i));
      }
      expectAccess1Dx1D(rel, iv, {-1, 6}, {-1, 6},
                        [&](int64_t i, int64_t a) {
                          return inDomain(i) && a == std::min(i, n);
                        },
                        {{syms[0], n}});
    }
  }
}

TEST(PiecewiseAccessTest, UnsupportedCases) {
  MLIRContext context(MLIRContext::Threading::DISABLED);

  // Semi-affine loop bound (d0 * s0) is unsupported in piecewise getIndexSet.
  {
    OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
      %S = "test.sym"() : () -> index
      affine.for %i = 0 to 4 {
        affine.for %j = 0 to affine_map<(d0)[s0] -> (d0 * s0)>(%i)[%S] {}
      }
    )mlir");
    ASSERT_TRUE(module);
    SmallVector<Operation *, 4> loops, memOps;
    collectLoopsAndAccesses(*module, loops, memOps);
    ASSERT_EQ(loops.size(), 2u);
    PresburgerSet domain =
        PresburgerSet::getEmpty(PresburgerSpace::getSetSpace());
    EXPECT_TRUE(failed(affine::getIndexSet(loops, domain)));
  }

  // Semi-affine subscript (d0 * s0) is unsupported in both access overloads.
  {
    OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
      %A = "test.memref"() : () -> memref<16xf32>
      %S = "test.sym"() : () -> index
      affine.for %i = 0 to 4 {
        %p = affine.apply affine_map<(d0)[s0] -> (d0 * s0)>(%i)[%S]
        %v = affine.load %A[%p] : memref<16xf32>
      }
    )mlir");
    ASSERT_TRUE(module);
    SmallVector<Operation *, 4> loops, memOps;
    collectLoopsAndAccesses(*module, loops, memOps);
    ASSERT_EQ(loops.size(), 1u);
    ASSERT_EQ(memOps.size(), 1u);

    affine::MemRefAccess access(memOps[0]);
    PresburgerRelation rel =
        PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
    EXPECT_TRUE(failed(access.getAccessRelation(rel)));

    affine::FlatAffineValueConstraints flatDomain;
    ASSERT_TRUE(succeeded(affine::getIndexSet(loops, &flatDomain)));
    affine::AffineValueMap accessMap;
    access.getAccessMap(&accessMap);
    EXPECT_TRUE(failed(affine::getAccessRelation(accessMap, flatDomain, rel)));
  }
}

TEST(PiecewiseAccessTest, ConvexMinUpperBoundsAndPiecewiseAccess) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<5xf32>
    %val = "test.val"() : () -> f32
    affine.for %i0 = 0 to 5 {
      %ub1 = affine.min affine_map<(d0) -> (d0 + 4, 5)>(%i0)
      affine.for %i1 = 0 to affine_map<(d0) -> (d0)>(%ub1) {
        %ub2 = affine.min affine_map<(d0) -> (d0 + 4, 5)>(%i1)
        affine.for %i2 = 0 to affine_map<(d0) -> (d0)>(%ub2) {
          %ub3 = affine.min affine_map<(d0) -> (d0 + 4, 5)>(%i2)
          affine.for %i3 = 0 to affine_map<(d0) -> (d0)>(%ub3) {
            %ub4 = affine.min affine_map<(d0) -> (d0 + 4, 5)>(%i3)
            affine.for %i4 = 0 to affine_map<(d0) -> (d0)>(%ub4) {
              %ub5 = affine.min affine_map<(d0) -> (d0 + 4, 5)>(%i4)
              affine.for %i5 = 0 to affine_map<(d0) -> (d0)>(%ub5) {
                %ub6 = affine.min affine_map<(d0) -> (d0 + 4, 5)>(%i5)
                affine.for %i6 = 0 to affine_map<(d0) -> (d0)>(%ub6) {
                  %x = affine.min affine_map<(d0) -> (d0, 2)>(%i6)
                  affine.store %val, %A[%x] : memref<5xf32>
                }
              }
            }
          }
        }
      }
    }
  )mlir");
  ASSERT_TRUE(module);

  SmallVector<Operation *, 8> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 7u);
  ASSERT_EQ(memOps.size(), 1u);
  SmallVector<Value, 4> ivs = getLoopIVs(loops);

  // Six conjunctive min upper bounds keep the domain convex, so only the
  // two-branch subscript splits the access relation.
  PresburgerRelation accessRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(
      succeeded(affine::MemRefAccess(memOps[0]).getAccessRelation(accessRel)));
  ASSERT_EQ(accessRel.getNumDomainVars(), 7u);
  ASSERT_EQ(accessRel.getNumRangeVars(), 1u);
  EXPECT_EQ(accessRel.getNumDisjuncts(), 2u);

  SmallVector<int64_t, 8> pt;
  verifyIdsAndBindSymbols(accessRel, VarKind::Domain, ivs, {}, pt);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  // Representative points covering both subscript branches and both upper-bound
  // terms (d0 + 4 and 5).
  EXPECT_TRUE(
      accessRel.containsPoint(ArrayRef<int64_t>({0, 0, 0, 0, 0, 0, 1, 1})));
  EXPECT_TRUE(
      accessRel.containsPoint(ArrayRef<int64_t>({1, 4, 4, 4, 4, 4, 4, 2})));
  EXPECT_FALSE(
      accessRel.containsPoint(ArrayRef<int64_t>({0, 0, 0, 0, 0, 0, 3, 3})));
  EXPECT_FALSE(
      accessRel.containsPoint(ArrayRef<int64_t>({0, 0, 0, 0, 0, 0, 1, 2})));
  EXPECT_FALSE(
      accessRel.containsPoint(ArrayRef<int64_t>({0, 4, 0, 0, 0, 0, 0, 0})));
  EXPECT_FALSE(
      accessRel.containsPoint(ArrayRef<int64_t>({1, 4, 4, 4, 4, 4, 5, 2})));
}

TEST(PiecewiseAccessTest, SplitOnlyWhenAccessUsesMinValue) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<5x8xf32>
    affine.for %i = 0 to 5 {
      %x = affine.min affine_map<(d0) -> (d0 + 1, 3)>(%i)
      affine.for %j = 0 to affine_map<(d0) -> (d0 * 2 - 1)>(%x) {
        %v = affine.load %A[%i, %j] : memref<5x8xf32>
        %w = affine.load %A[%i, %x] : memref<5x8xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  SmallVector<Operation *, 4> loops, accesses;
  collectLoopsAndAccesses(*module, loops, accesses);
  ASSERT_EQ(accesses.size(), 2u);
  SmallVector<Value, 4> ivs = getLoopIVs(loops);

  // Flat getIndexSet does not expand IV-dependent min/max bounds, while
  // addAffineLoopDomain projects them directly so tiling sees i/j coupling.
  affine::FlatAffineValueConstraints rawFlat;
  EXPECT_TRUE(failed(affine::getIndexSet(loops, &rawFlat)));

  affine::FlatAffineValueConstraints flat(ivs.size(), /*numSymbols=*/0,
                                          /*numLocals=*/0, ivs);
  for (Operation *loop : loops)
    ASSERT_TRUE(succeeded(affine::addAffineLoopDomain(flat, loop)));
  ASSERT_EQ(flat.getNumDimVars(), 2u);
  EXPECT_EQ(flat.getNumLocalVars(), 0u);
  EXPECT_FALSE(flat.isHyperRectangular(0, 2));

  // PresburgerSet getIndexSet succeeds directly with zero remaining splits.
  PresburgerSet domain =
      PresburgerSet::getEmpty(PresburgerSpace::getSetSpace());
  ASSERT_TRUE(succeeded(affine::getIndexSet(loops, domain)));
  EXPECT_EQ(domain.getNumDisjuncts(), 1u);
  SmallVector<int64_t, 4> domPt;
  verifyIdsAndBindSymbols(domain, VarKind::SetDim, ivs, {}, domPt);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  for (int64_t i : llvm::seq<int64_t>(0, 5)) {
    domPt[0] = i;
    int64_t x = std::min<int64_t>(i + 1, 3);
    for (int64_t j : llvm::seq<int64_t>(0, 6)) {
      domPt[1] = j;
      EXPECT_EQ(domain.containsPoint(domPt), j < 2 * x - 1);
    }
  }

  FailureOr<affine::AffineValueAnalysis> analysis =
      affine::AffineValueAnalysis::createForOps(loops);
  ASSERT_TRUE(succeeded(analysis));
  EXPECT_EQ(analysis->getNumMinMaxDefs(), 0u);
  for (Operation *op : accesses) {
    bool usesMin = op == accesses.back();
    auto expected = [usesMin](int64_t i, int64_t j, int64_t a, int64_t b) {
      int64_t x = std::min<int64_t>(i + 1, 3);
      return j < 2 * x - 1 && a == i && b == (usesMin ? x : j);
    };

    affine::AffineValueMap map;
    affine::MemRefAccess access(op);
    access.getAccessMap(&map);
    PresburgerRelation rel =
        PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
    ASSERT_TRUE(succeeded(analysis->buildAccessRelation(map, rel)));
    EXPECT_EQ(rel.getNumDisjuncts(), usesMin ? 2u : 1u);
    expectAccess2Dx2D(rel, ivs, {0, 4}, {0, 5}, {0, 4}, {0, 5}, expected);

    // MemRefAccess fallback must succeed even when polarity projection leaves
    // zero min/max definitions for the access that does not reference %x.
    PresburgerRelation memRel =
        PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
    ASSERT_TRUE(succeeded(access.getAccessRelation(memRel)));
    EXPECT_EQ(memRel.getNumDisjuncts(), usesMin ? 2u : 1u);
    expectAccess2Dx2D(memRel, ivs, {0, 4}, {0, 5}, {0, 4}, {0, 5}, expected);
  }
}

TEST(PiecewiseAccessTest, MinUsedInBothBoundDirections) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    affine.for %i = 0 to 5 {
      %x = affine.min affine_map<(d0) -> (d0, 2)>(%i)
      affine.for %j = affine_map<(d0) -> (d0)>(%x)
                   to affine_map<(d0) -> (d0 + 2)>(%x) {}
    }
  )mlir");
  ASSERT_TRUE(module);
  SmallVector<Operation *, 4> loops, accesses;
  collectLoopsAndAccesses(*module, loops, accesses);
  ASSERT_EQ(loops.size(), 2u);

  // Using only x <= i and x <= 2 would admit j below the true lower bound.
  affine::FlatAffineValueConstraints flat;
  EXPECT_TRUE(failed(affine::getIndexSet(loops, &flat)));
  PresburgerSet domain =
      PresburgerSet::getEmpty(PresburgerSpace::getSetSpace());
  ASSERT_TRUE(succeeded(affine::getIndexSet(loops, domain)));
  for (int64_t i : llvm::seq<int64_t>(0, 5)) {
    int64_t x = std::min<int64_t>(i, 2);
    for (int64_t j : llvm::seq<int64_t>(-1, 5))
      EXPECT_EQ(domain.containsPoint(ArrayRef<int64_t>({i, j})),
                x <= j && j < x + 2);
  }
}

TEST(PiecewiseAccessTest, PointDomainWithFreeTileIV) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    affine.for %t = 0 to 3 {
      %end = affine.min affine_map<(d0) -> (d0 * 4 + 4, 15)>(%t)
      affine.for %i = 0 to affine_map<(d0) -> (d0)>(%end) step 2 {}
    }
  )mlir");
  ASSERT_TRUE(module);
  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 2u);
  SmallVector<Value, 4> ivs = getLoopIVs(loops);

  // Schedule projection puts point IVs first and leaves outer tiles free.
  affine::FlatAffineValueConstraints domain;
  domain.appendDimVar({ivs[1], ivs[0]});
  ASSERT_TRUE(succeeded(affine::addAffineLoopDomain(domain, loops[1])));
  ASSERT_EQ(domain.getNumDimVars(), 2u);
  EXPECT_EQ(domain.getValue(0), ivs[1]);
  EXPECT_EQ(domain.getValue(1), ivs[0]);
  PresburgerSet points(domain);
  for (int64_t t : llvm::seq<int64_t>(0, 5))
    for (int64_t i : llvm::seq<int64_t>(-1, 17))
      EXPECT_EQ(points.containsPoint(ArrayRef<int64_t>({i, t})),
                i >= 0 && i < std::min<int64_t>(4 * t + 4, 15) && i % 2 == 0);
}

TEST(PiecewiseAccessTest, ParallelBoundsShareOneSplit) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<4x4xf32>
    affine.for %i = 0 to 5 {
      %x = affine.min affine_map<(d0) -> (d0 + 1, 3)>(%i)
      %y = affine.max affine_map<(d0) -> (4 - d0, 2)>(%i)
      affine.parallel (%j, %k) = (0, 0) to (%x, %y) {
        %v = affine.load %A[%j, %k] : memref<4x4xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  SmallVector<Operation *, 4> loops, memOps, ops;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(memOps.size(), 1u);
  affine::getEnclosingAffineOps(*memOps.front(), &ops);

  // Both bounds share the same operand list. Only %y needs a split.
  affine::AffineValueAnalysisOptions options;
  options.maxMinMaxOps = 1;
  FailureOr<affine::AffineValueAnalysis> analysis =
      affine::AffineValueAnalysis::createForOps(ops, memOps.front(), options);
  ASSERT_TRUE(succeeded(analysis));
  PresburgerSet domain =
      PresburgerSet::getEmpty(PresburgerSpace::getSetSpace());
  ASSERT_TRUE(succeeded(analysis->buildDomainSet(domain)));
  EXPECT_EQ(domain.getNumDisjuncts(), 2u);
  for (int64_t i : llvm::seq<int64_t>(0, 5))
    for (int64_t j : llvm::seq<int64_t>(0, 4))
      for (int64_t k : llvm::seq<int64_t>(0, 5))
        EXPECT_EQ(domain.containsPoint(ArrayRef<int64_t>({i, j, k})),
                  j < std::min<int64_t>(i + 1, 3) &&
                      k < std::max<int64_t>(4 - i, 2));
}

TEST(PiecewiseAccessTest, SharedMinMaxAcrossBoundIfAndAccess) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<16x8xf32>
    affine.for %i = 0 to 5 {
      %m = affine.max affine_map<(d0) -> (d0, 2)>(%i)
      %m1 = affine.apply affine_map<(d0) -> (d0 + 1)>(%m)
      affine.for %j = 0 to affine_map<(d0) -> (d0)>(%m1) {
        affine.if affine_set<(d0, d1) : (d1 - d0 + 2 >= 0)>(%m1, %j) {
          %idx = affine.apply affine_map<(d0, d1) -> (d0 + d1)>(%m1, %j)
          %v = affine.load %A[%idx, %m] : memref<16x8xf32>
        }
      }
    }
  )mlir");
  ASSERT_TRUE(module);

  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 2u);
  ASSERT_EQ(memOps.size(), 1u);
  SmallVector<Value, 4> ivs = getLoopIVs(loops);

  SmallVector<Operation *, 4> enclosing;
  affine::getEnclosingAffineOps(*memOps[0], &enclosing);

  // Reusing %m across the loop bound, affine.if, and access through
  // affine.apply must keep unique IVs and only two disjuncts.
  PresburgerSet domain =
      PresburgerSet::getEmpty(PresburgerSpace::getSetSpace());
  ASSERT_TRUE(succeeded(affine::getIndexSet(enclosing, domain)));
  ASSERT_EQ(domain.getNumDomainVars(), 0u);
  ASSERT_EQ(domain.getNumRangeVars(), 2u);
  EXPECT_EQ(domain.getNumDisjuncts(), 2u);

  SmallVector<int64_t, 4> domPt;
  verifyIdsAndBindSymbols(domain, VarKind::SetDim, ivs, {}, domPt);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  PresburgerRelation accessRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(
      succeeded(affine::MemRefAccess(memOps[0]).getAccessRelation(accessRel)));
  EXPECT_EQ(accessRel.getNumDisjuncts(), 2u);

  auto expected = [](int64_t i, int64_t j, int64_t a0, int64_t a1) {
    if (i < 0 || i >= 5)
      return false;
    int64_t m = std::max<int64_t>(i, 2);
    int64_t m1 = m + 1;
    return j >= 0 && j < m1 && j >= m - 1 && a0 == m1 + j && a1 == m;
  };
  expectAccess2Dx2D(accessRel, ivs, {-1, 5}, {-1, 5}, {0, 9}, {0, 5}, expected);
}

TEST(PiecewiseAccessTest, StandaloneAffineValueAnalysis) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    affine.for %i = 0 to 7 {
      %x = affine.max affine_map<(d0) -> (d0, 6 - d0)>(%i)
      %y = affine.apply affine_map<(d0) -> (d0 + 1)>(%x)
      %z = affine.min affine_map<(d0) -> (d0, 1)>(%i)
      "test.use"(%x, %y, %z) : (index, index, index) -> ()
    }
  )mlir");
  ASSERT_TRUE(module);

  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 1u);
  affine::AffineForOp forOp = cast<affine::AffineForOp>(loops[0]);
  Value iv = forOp.getInductionVar();
  Operation &maxOp = forOp.getBody()->front();
  Operation *applyOp = maxOp.getNextNode();
  Value maxVal = maxOp.getResult(0);
  Value applyVal = applyOp->getResult(0);
  Value minVal = applyOp->getNextNode()->getResult(0);

  // Tight branch budget ensures independent getValueRelation queries do not
  // accumulate unrelated min/max splits on the same analysis instance.
  affine::AffineValueAnalysisOptions options;
  options.maxBranches = 2;
  options.maxMinMaxOps = 1;
  FailureOr<affine::AffineValueAnalysis> analysis =
      affine::AffineValueAnalysis::createForOps(loops, nullptr, options);
  ASSERT_TRUE(succeeded(analysis));

  PresburgerRelation applyRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(succeeded(analysis->getValueRelation(applyVal, applyRel)));
  EXPECT_EQ(applyRel.getNumDisjuncts(), 2u);
  expectAccess1Dx1D(applyRel, iv, {-1, 7}, {0, 8}, [](int64_t i, int64_t y) {
    return i >= 0 && i < 7 && y == std::max<int64_t>(i, 6 - i) + 1;
  });

  // The tie point (i = 3, y = 4) must be covered by exactly one disjunct.
  unsigned tieMatches = 0;
  for (const IntegerRelation &disjunct : applyRel.getAllDisjuncts())
    tieMatches +=
        disjunct.containsPointNoLocal(ArrayRef<int64_t>({3, 4})).has_value()
            ? 1u
            : 0u;
  EXPECT_EQ(tieMatches, 1u);

  PresburgerRelation minRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(succeeded(analysis->getValueRelation(minVal, minRel)));
  EXPECT_EQ(minRel.getNumDisjuncts(), 2u);
  expectAccess1Dx1D(minRel, iv, {-1, 7}, {-1, 3}, [](int64_t i, int64_t z) {
    return i >= 0 && i < 7 && z == std::min<int64_t>(i, 1);
  });

  // The second definition exceeds the budget. Roll back the first one too.
  EXPECT_TRUE(failed(analysis->registerValues({minVal, maxVal})));
  EXPECT_FALSE(analysis->getBaseConstraints().containsVar(minVal));
  EXPECT_TRUE(analysis->getBaseConstraints().containsVar(iv));
  EXPECT_EQ(analysis->getNumMinMaxDefs(), 0u);

  // The budget is available again, and repeated values share one definition.
  ASSERT_TRUE(succeeded(analysis->registerValues(maxVal)));
  ASSERT_TRUE(succeeded(analysis->registerValues({maxVal, maxVal})));
  PresburgerRelation maxRel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  ASSERT_TRUE(succeeded(analysis->getValueRelation(maxVal, maxRel)));
  EXPECT_EQ(maxRel.getNumDisjuncts(), 2u);
  expectAccess1Dx1D(maxRel, iv, {-1, 7}, {0, 7}, [](int64_t i, int64_t x) {
    return i >= 0 && i < 7 && x == std::max<int64_t>(i, 6 - i);
  });
}

TEST(PiecewiseAccessTest, CreateForOpsParallelIfAndUnsupported) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<8xf32>
    affine.parallel (%i, %j) = (0, 0) to (3, 4) {
      affine.if affine_set<(d0, d1) : (d0 + d1 - 2 >= 0)>(%i, %j) {
        %v0 = affine.load %A[%i] : memref<8xf32>
      } else {
        %m0 = affine.max affine_map<(d0) -> (d0, 1)>(%i)
        %v1 = affine.load %A[%m0] : memref<8xf32>
      }
    }
    affine.for %k = 0 to 6 step 2 {
      %m1 = affine.min affine_map<(d0) -> (d0, 2)>(%k)
      %v2 = affine.load %A[%m1] : memref<8xf32>
    }
    affine.parallel (%p, %q) = (0, 0) to (4, 4) step (1, 2) {
      %m2 = affine.min affine_map<(d0) -> (d0, 2)>(%q)
      %v3 = affine.load %A[%m2] : memref<8xf32>
    }
  )mlir");
  ASSERT_TRUE(module);

  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(memOps.size(), 4u);

  // Unit-step affine.parallel with multiple IVs and affine.if then-branch.
  SmallVector<Operation *, 4> thenOps;
  affine::getEnclosingAffineOps(*memOps[0], &thenOps);
  FailureOr<affine::AffineValueAnalysis> okAnalysis =
      affine::AffineValueAnalysis::createForOps(thenOps, memOps[0]);
  ASSERT_TRUE(succeeded(okAnalysis));
  PresburgerSet domain =
      PresburgerSet::getEmpty(PresburgerSpace::getSetSpace());
  ASSERT_TRUE(succeeded(okAnalysis->buildDomainSet(domain)));
  affine::AffineParallelOp parOp = cast<affine::AffineParallelOp>(thenOps[0]);
  SmallVector<Value, 2> parIVs(parOp.getIVs().begin(), parOp.getIVs().end());
  SmallVector<int64_t, 4> domPt;
  verifyIdsAndBindSymbols(domain, VarKind::SetDim, parIVs, {}, domPt);
  EXPECT_TRUE(domain.containsPoint(ArrayRef<int64_t>({1, 1})));
  EXPECT_TRUE(domain.containsPoint(ArrayRef<int64_t>({2, 3})));
  EXPECT_FALSE(domain.containsPoint(ArrayRef<int64_t>({0, 1})));
  EXPECT_FALSE(domain.containsPoint(ArrayRef<int64_t>({3, 0})));

  // The PresburgerSet overload follows the unit-step restriction of
  // AffineValueAnalysis even when the flat builder accepts the loop.
  for (Operation *memOp : ArrayRef<Operation *>(memOps).drop_front(2)) {
    SmallVector<Operation *, 4> ops;
    affine::getEnclosingAffineOps(*memOp, &ops);
    EXPECT_TRUE(failed(affine::getIndexSet(ops, domain)));
  }

  // Reject else-region access and non-unit-step affine.for / affine.parallel
  // in both createForOps and MemRefAccess with min/max subscripts.
  for (Operation *memOp : ArrayRef<Operation *>(memOps).drop_front()) {
    SmallVector<Operation *, 4> ops;
    affine::getEnclosingAffineOps(*memOp, &ops);
    EXPECT_TRUE(failed(affine::AffineValueAnalysis::createForOps(ops, memOp)));
    PresburgerRelation rel =
        PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
    EXPECT_TRUE(failed(affine::MemRefAccess(memOp).getAccessRelation(rel)));
  }
}

TEST(PiecewiseAccessTest, EmptyDomainSemiAffineAccess) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<16xf32>
    %S = "test.sym"() : () -> index
    affine.for %i = 0 to 0 {
      %x = affine.min affine_map<(d0) -> (d0, 2)>(%i)
      %p = affine.apply affine_map<(d0)[s0] -> (d0 * s0)>(%x)[%S]
      %v = affine.load %A[%p] : memref<16xf32>
    }
  )mlir");
  ASSERT_TRUE(module);

  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 1u);
  ASSERT_EQ(memOps.size(), 1u);
  Value iv = getLoopIVs(loops)[0];
  SmallVector<Value, 4> syms = collectTopLevelValues(*module, "test.sym");
  ASSERT_EQ(syms.size(), 1u);

  PresburgerRelation rel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  affine::MemRefAccess access(memOps[0]);
  ASSERT_TRUE(succeeded(access.getAccessRelation(rel)));
  EXPECT_TRUE(rel.isIntegerEmpty());
  ASSERT_EQ(rel.getNumDomainVars(), 1u);
  ASSERT_EQ(rel.getNumRangeVars(), 1u);

  SmallVector<int64_t, 4> pt;
  verifyIdsAndBindSymbols(rel, VarKind::Domain, {iv}, {{syms[0], 0}}, pt);
}

TEST(PiecewiseAccessTest, LocalDivBranchAndSubscriptWithUnusedIV) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseAffineModule(context, R"mlir(
    %A = "test.memref"() : () -> memref<8xf32>
    affine.for %i = 0 to 6 {
      affine.for %j = 0 to 3 {
        %x = affine.max affine_map<(d0) -> (d0 floordiv 2, 1)>(%i)
        %idx = affine.apply affine_map<(d0, d1) -> (d0 + d1 mod 3)>(%x, %i)
        %v = affine.load %A[%idx] : memref<8xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);

  SmallVector<Operation *, 4> loops, memOps;
  collectLoopsAndAccesses(*module, loops, memOps);
  ASSERT_EQ(loops.size(), 2u);
  ASSERT_EQ(memOps.size(), 1u);
  SmallVector<Value, 4> ivs = getLoopIVs(loops);

  PresburgerRelation rel =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace());
  affine::MemRefAccess access(memOps[0]);
  ASSERT_TRUE(succeeded(access.getAccessRelation(rel)));
  ASSERT_EQ(rel.getNumDomainVars(), 2u);
  ASSERT_EQ(rel.getNumRangeVars(), 1u);

  SmallVector<int64_t, 4> pt;
  verifyIdsAndBindSymbols(rel, VarKind::Domain, ivs, {}, pt);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  // Exact points covering both max(i floordiv 2, 1) branches, i mod 3, and
  // bounds on the unreferenced IV %j.
  EXPECT_TRUE(rel.containsPoint(ArrayRef<int64_t>({0, 0, 1})));
  EXPECT_TRUE(rel.containsPoint(ArrayRef<int64_t>({1, 2, 2})));
  EXPECT_TRUE(rel.containsPoint(ArrayRef<int64_t>({2, 1, 3})));
  EXPECT_TRUE(rel.containsPoint(ArrayRef<int64_t>({4, 2, 3})));
  EXPECT_TRUE(rel.containsPoint(ArrayRef<int64_t>({5, 0, 4})));

  EXPECT_FALSE(rel.containsPoint(ArrayRef<int64_t>({1, 0, 1})));
  EXPECT_FALSE(rel.containsPoint(ArrayRef<int64_t>({4, 0, 2})));
  EXPECT_FALSE(rel.containsPoint(ArrayRef<int64_t>({4, 3, 3})));
  EXPECT_FALSE(rel.containsPoint(ArrayRef<int64_t>({4, -1, 3})));
  EXPECT_FALSE(rel.containsPoint(ArrayRef<int64_t>({6, 0, 3})));
}
} // namespace
