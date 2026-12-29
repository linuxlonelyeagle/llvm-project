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

  for (const IntegerRelation &disjunct : rel.getAllDisjuncts())
    EXPECT_TRUE(disjunct.getSpace().isAligned(space));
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
} // namespace
