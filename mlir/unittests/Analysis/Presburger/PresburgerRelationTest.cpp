//===- PresburgerRelationTest.cpp - Tests for PresburgerRelation class ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "mlir/Analysis/Presburger/PresburgerRelation.h"
#include "Parser.h"
#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Analysis/Presburger/Simplex.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <iostream>

using namespace mlir;
using namespace presburger;

TEST(PresburgerRelationTest, intersectDomainAndRange) {
  {
    PresburgerRelation rel = parsePresburgerRelationFromPresburgerSet(
        {// (x, y) -> (x + N, y - N)
         "(x, y, a, b)[N] : (x - a + N == 0, y - b - N == 0)",
         // (x, y) -> (x + y, x - y)
         "(x, y, a, b)[N] : (a - x - y == 0, b - x + y == 0)",
         // (x, y) -> (x - y, y - x)}
         "(x, y, a, b)[N] : (a - x + y == 0, b - y + x == 0)"},
        2);

    PresburgerSet set =
        parsePresburgerSet({// (2x, x)
                            "(a, b)[N] : (a - 2 * b == 0)",
                            // (x, -x)
                            "(a, b)[N] : (a + b == 0)",
                            // (N, N)
                            "(a, b)[N] : (a - N == 0, b - N == 0)"});

    PresburgerRelation expectedRel = parsePresburgerRelationFromPresburgerSet(
        {"(x, y, a, b)[N] : (x - a + N == 0, y - b - N == 0, x - 2 * y == 0)",
         "(x, y, a, b)[N] : (x - a + N == 0, y - b - N == 0, x + y == 0)",
         "(x, y, a, b)[N] : (x - a + N == 0, y - b - N == 0, x - N == 0, y - N "
         "== 0)",
         "(x, y, a, b)[N] : (a - x - y == 0, b - x + y == 0, x - 2 * y == 0)",
         "(x, y, a, b)[N] : (a - x - y == 0, b - x + y == 0, x + y == 0)",
         "(x, y, a, b)[N] : (a - x - y == 0, b - x + y == 0, x - N == 0, y - N "
         "== 0)",
         "(x, y, a, b)[N] : (a - x + y == 0, b - y + x == 0, x - 2 * y == 0)",
         "(x, y, a, b)[N] : (a - x + y == 0, b - y + x == 0, x + y == 0)",
         "(x, y, a, b)[N] : (a - x + y == 0, b - y + x == 0, x - N == 0, y - N "
         "== 0)"},
        2);

    PresburgerRelation computedRel = rel.intersectDomain(set);
    EXPECT_TRUE(computedRel.isEqual(expectedRel));
  }

  {
    PresburgerRelation rel = parsePresburgerRelationFromPresburgerSet(
        {// (x)[N] -> (x + N, x - N)
         "(x, a, b)[N] : (a - x - N == 0, b - x + N == 0)",
         // (x)[N] -> (x, -x)
         "(x, a, b)[N] : (a - x == 0, b + x == 0)",
         // (x)[N] -> (N - x, 2 * x)}
         "(x, a, b)[N] : (a - N + x == 0, b - 2 * x == 0)"},
        1);

    PresburgerSet set =
        parsePresburgerSet({// (2x, x)
                            "(a, b)[N] : (a - 2 * b == 0)",
                            // (x, -x)
                            "(a, b)[N] : (a + b == 0)",
                            // (N, N)
                            "(a, b)[N] : (a - N == 0, b - N == 0)"});

    PresburgerRelation expectedRel = parsePresburgerRelationFromPresburgerSet(
        {"(x, a, b)[N] : (a - x - N == 0, b - x + N == 0, a - 2 * b == 0)",
         "(x, a, b)[N] : (a - x - N == 0, b - x + N == 0, a + b == 0)",
         "(x, a, b)[N] : (a - x - N == 0, b - x + N == 0, a - N == 0, b - N "
         "== 0)",
         "(x, a, b)[N] : (a - x == 0, b + x == 0, a - 2 * b == 0)",
         "(x, a, b)[N] : (a - x == 0, b + x == 0, a + b == 0)",
         "(x, a, b)[N] : (a - x == 0, b + x == 0, a - N == 0, b - N "
         "== 0)",
         "(x, a, b)[N] : (a - N + x == 0, b - 2 * x == 0, a - 2 * b == 0)",
         "(x, a, b)[N] : (a - N + x == 0, b - 2 * x == 0, a + b == 0)",
         "(x, a, b)[N] : (a - N + x == 0, b - 2 * x == 0, a - N == 0, b - N "
         "== 0)"},
        1);

    PresburgerRelation computedRel = rel.intersectRange(set);
    EXPECT_TRUE(computedRel.isEqual(expectedRel));
  }
}

TEST(PresburgerRelationTest, applyDomainAndRange) {
  {
    PresburgerRelation map1 = parsePresburgerRelationFromPresburgerSet(
        {// (x, y) -> (y, x)
         "(x, y, a, b)[N] : (y - a == 0, x - b == 0)",
         // (x, y) -> (x + N, y - N)
         "(x, y, a, b)[N] : (x - a + N == 0, y - b - N == 0)"},
        2);
    PresburgerRelation map2 = parsePresburgerRelationFromPresburgerSet(
        {// (x, y) -> (x - y)
         "(x, y, r)[N] : (x - y - r == 0)",
         // (x, y) -> N
         "(x, y, r)[N] : (N - r == 0)"},
        2);

    map1.applyDomain(map2);

    PresburgerRelation map3 = parsePresburgerRelationFromPresburgerSet(
        {// (y - x) -> (x, y)
         "(r, x, y)[N] : (y - x - r == 0)",
         // (x - y - 2N) -> (x, y)
         "(r, x, y)[N] : (x - y - 2 * N - r == 0)",
         // (x, y) -> N
         "(r, x, y)[N] : (N - r == 0)"},
        1);

    EXPECT_TRUE(map1.isEqual(map3));
  }
}

TEST(PresburgerRelationTest, inverse) {
  {
    PresburgerRelation rel = parsePresburgerRelationFromPresburgerSet(
        {// (x, y) -> (-y, -x)
         "(x, y, a, b)[N] : (y + a == 0, x + b == 0)",
         // (x, y) -> (x + N, y - N)
         "(x, y, a, b)[N] : (x - a + N == 0, y - b - N == 0)"},
        2);

    rel.inverse();

    PresburgerRelation inverseRel = parsePresburgerRelationFromPresburgerSet(
        {// (x, y) -> (-y, -x)
         "(x, y, a, b)[N] : (y + a == 0, x + b == 0)",
         // (x, y) -> (x - N, y + N)
         "(x, y, a, b)[N] : (x - N - a == 0, y + N - b == 0)"},
        2);

    EXPECT_TRUE(rel.isEqual(inverseRel));
  }
}

TEST(PresburgerRelationTest, symbolicLexOpt) {
  PresburgerRelation rel1 = parsePresburgerRelationFromPresburgerSet(
      {"(x, y)[N, M] : (x >= 0, y >= 0, N - 1 >= 0, M >= 0, M - 2 * N - 1>= 0, "
       "2 * N - x >= 0, 2 * N - y >= 0)",
       "(x, y)[N, M] : (x >= 0, y >= 0, N - 1 >= 0, M >= 0, M - 2 * N - 1>= 0, "
       "x - N >= 0, M - x >= 0, y - 2 * N >= 0, M - y >= 0)"},
      1);

  SymbolicLexOpt lexmin1 = rel1.findSymbolicIntegerLexMin();

  PWMAFunction expectedLexMin1 = parsePWMAF({
      {"(x)[N, M] : (x >= 0, N - 1 >= 0, M >= 0, M - 2 * N - 1 >= 0, "
       "2 * N - x >= 0)",
       "(x)[N, M] -> (0)"},
      {"(x)[N, M] : (x >= 0, N - 1 >= 0, M >= 0, M - 2 * N - 1 >= 0, "
       "x - 2 * N- 1 >= 0, M - x >= 0)",
       "(x)[N, M] -> (2 * N)"},
  });

  SymbolicLexOpt lexmax1 = rel1.findSymbolicIntegerLexMax();

  PWMAFunction expectedLexMax1 = parsePWMAF({
      {"(x)[N, M] : (x >= 0, N - 1 >= 0, M >= 0, M - 2 * N - 1 >= 0, "
       "N - 1 - x  >= 0)",
       "(x)[N, M] -> (2 * N)"},
      {"(x)[N, M] : (x >= 0, N - 1 >= 0, M >= 0, M - 2 * N - 1 >= 0, "
       "x - N >= 0, M - x >= 0)",
       "(x)[N, M] -> (M)"},
  });

  EXPECT_TRUE(lexmin1.unboundedDomain.isIntegerEmpty());
  EXPECT_TRUE(lexmin1.lexopt.isEqual(expectedLexMin1));
  EXPECT_TRUE(lexmax1.unboundedDomain.isIntegerEmpty());
  EXPECT_TRUE(lexmax1.lexopt.isEqual(expectedLexMax1));

  PresburgerRelation rel2 = parsePresburgerRelationFromPresburgerSet(
      // x or y or z
      // lexmin = (x, 0, 1 - x)
      // lexmax = (x, 1, 1)
      {"(x, y, z) : (x >= 0, y >= 0, z >= 0, 1 - x >= 0, 1 - y >= 0, "
       "1 - z >= 0, x + y + z - 1 >= 0)",
       // (x or y) and (y or z) and (z or x)
       // lexmin = (x, 1 - x, 1)
       // lexmax = (x, 1, 1)
       "(x, y, z) : (x >= 0, y >= 0, z >= 0, 1 - x >= 0, 1 - y >= 0, "
       "1 - z >= 0, x + y - 1 >= 0, y + z - 1 >= 0, z + x - 1 >= 0)",
       // x => (not y) or (not z)
       // lexmin = (x, 0, 0)
       // lexmax = (x, 1, 1 - x)
       "(x, y, z) : (x >= 0, y >= 0, z >= 0, 1 - x >= 0, 1 - y >= 0, "
       "1 - z >= 0, 2 - x - y - z >= 0)"},
      1);

  SymbolicLexOpt lexmin2 = rel2.findSymbolicIntegerLexMin();

  PWMAFunction expectedLexMin2 =
      parsePWMAF({{"(x) : (x >= 0, 1 - x >= 0)", "(x) -> (0, 0)"}});

  SymbolicLexOpt lexmax2 = rel2.findSymbolicIntegerLexMax();

  PWMAFunction expectedLexMax2 =
      parsePWMAF({{"(x) : (x >= 0, 1 - x >= 0)", "(x) -> (1, 1)"}});

  EXPECT_TRUE(lexmin2.unboundedDomain.isIntegerEmpty());
  EXPECT_TRUE(lexmin2.lexopt.isEqual(expectedLexMin2));
  EXPECT_TRUE(lexmax2.unboundedDomain.isIntegerEmpty());
  EXPECT_TRUE(lexmax2.lexopt.isEqual(expectedLexMax2));

  PresburgerRelation rel3 = parsePresburgerRelationFromPresburgerSet(
      // (x => u or v or w) and (x or v) and (x or (not w))
      // lexmin = (x, 0, 0, 1 - x)
      // lexmax = (x, 1, 1 - x, x)
      {"(x, u, v, w) : (x >= 0, u >= 0, v >= 0, w >= 0, 1 - x >= 0, "
       "1 - u >= 0, 1 - v >= 0, 1 - w >= 0, -x + u + v + w >= 0, "
       "x + v - 1 >= 0, x - w >= 0)",
       // x => (u => (v => w)) and (x or (not v)) and (x or (not w))
       // lexmin = (x, 0, 0, x)
       // lexmax = (x, 1, x, x)
       "(x, u, v, w) : (x >= 0, u >= 0, v >= 0, w >= 0, 1 - x >= 0, "
       "1 - u >= 0, 1 - v >= 0, 1 - w >= 0, -x - u - v + w + 2 >= 0, "
       "x - v >= 0, x - w >= 0)",
       // (x or (u or (not v))) and ((not x) or ((not u) or w))
       // and (x or (not v)) and (x or (not w))
       // lexmin = (x, 0, 0, x)
       // lexmax = (x, 1, x, x)
       "(x, u, v, w) : (x >= 0, u >= 0, v >= 0, w >= 0, 1 - x >= 0, "
       "1 - u >= 0, 1 - v >= 0, 1 - w >= 0, x + u - v >= 0, x - u + w >= 0, "
       "x - v >= 0, x - w >= 0)"},
      1);

  SymbolicLexOpt lexmin3 = rel3.findSymbolicIntegerLexMin();

  PWMAFunction expectedLexMin3 =
      parsePWMAF({{"(x) : (x >= 0, 1 - x >= 0)", "(x) -> (0, 0, 0)"}});

  SymbolicLexOpt lexmax3 = rel3.findSymbolicIntegerLexMax();

  PWMAFunction expectedLexMax3 =
      parsePWMAF({{"(x) : (x >= 0, 1 - x >= 0)", "(x) -> (1, 1, x)"}});

  EXPECT_TRUE(lexmin3.unboundedDomain.isIntegerEmpty());
  EXPECT_TRUE(lexmin3.lexopt.isEqual(expectedLexMin3));
  EXPECT_TRUE(lexmax3.unboundedDomain.isIntegerEmpty());
  EXPECT_TRUE(lexmax3.lexopt.isEqual(expectedLexMax3));
}

TEST(PresburgerRelationTest, getDomainAndRangeSet) {
  PresburgerRelation rel = parsePresburgerRelationFromPresburgerSet(
      {// (x, y) -> (x + N, y - N)
       "(x, y, a, b)[N] : (a >= 0, b >= 0, N - a >= 0, N - b >= 0, x - a + N "
       "== 0, y - b - N == 0)",
       // (x, y) -> (- y, - x)
       "(x, y, a, b)[N] : (a >= 0, b >= 0, 2 * N - a >= 0, 2 * N - b >= 0, a + "
       "y == 0, b + x == 0)"},
      2);

  PresburgerSet domainSet = rel.getDomainSet();

  PresburgerSet expectedDomainSet = parsePresburgerSet(
      {"(x, y)[N] : (x + N >= 0, -x >= 0, y - N >= 0, 2 * N - y >= 0)",
       "(x, y)[N] : (x + 2 * N >= 0, -x >= 0, y + 2 * N >= 0, -y >= 0)"});

  EXPECT_TRUE(domainSet.isEqual(expectedDomainSet));

  PresburgerSet rangeSet = rel.getRangeSet();

  PresburgerSet expectedRangeSet = parsePresburgerSet(
      {"(x, y)[N] : (x >= 0, 2 * N - x >= 0, y >= 0, 2 * N - y >= 0)"});

  EXPECT_TRUE(rangeSet.isEqual(expectedRangeSet));
}

TEST(PresburgerRelationTest, convertVarKind) {
  PresburgerSpace space = PresburgerSpace::getRelationSpace(2, 1, 3, 0);

  IntegerRelation disj1 = parseRelationFromSet(
                      "(x, y, a)[U, V, W] : (x - U == 0, y + a - W == 0,"
                      "U - V >= 0, y - a >= 0)",
                      2),
                  disj2 = parseRelationFromSet(
                      "(x, y, a)[U, V, W] : (x + y - U == 0, x - a + V == 0,"
                      "V - U >= 0, y + a >= 0)",
                      2);

  PresburgerRelation rel(disj1);
  rel.unionInPlace(disj2);

  // Make a few kind conversions.
  rel.convertVarKind(VarKind::Domain, 0, 1, VarKind::Range, 0);
  rel.convertVarKind(VarKind::Symbol, 1, 2, VarKind::Domain, 1);
  rel.convertVarKind(VarKind::Symbol, 0, 1, VarKind::Range, 1);

  // Expected rel.
  disj1.convertVarKind(VarKind::Domain, 0, 1, VarKind::Range, 0);
  disj1.convertVarKind(VarKind::Symbol, 1, 3, VarKind::Domain, 1);
  disj1.convertVarKind(VarKind::Symbol, 0, 1, VarKind::Range, 1);
  disj2.convertVarKind(VarKind::Domain, 0, 1, VarKind::Range, 0);
  disj2.convertVarKind(VarKind::Symbol, 1, 3, VarKind::Domain, 1);
  disj2.convertVarKind(VarKind::Symbol, 0, 1, VarKind::Range, 1);

  PresburgerRelation expectedRel(disj1);
  expectedRel.unionInPlace(disj2);

  // Check if var counts are correct.
  EXPECT_EQ(rel.getNumDomainVars(), 3u);
  EXPECT_EQ(rel.getNumRangeVars(), 3u);
  EXPECT_EQ(rel.getNumSymbolVars(), 0u);

  // Check if identifiers are transferred correctly.
  EXPECT_TRUE(expectedRel.isEqual(rel));
}

static void expectSpacesAlignedWithIds(const PresburgerRelation &rel) {
  const PresburgerSpace &topSpace = rel.getSpace();
  EXPECT_TRUE(topSpace.isUsingIds());
  for (unsigned i = 0, e = rel.getNumDisjuncts(); i < e; ++i) {
    const PresburgerSpace &disjSpace = rel.getDisjunct(i).getSpace();
    EXPECT_TRUE(disjSpace.isUsingIds());
    EXPECT_TRUE(topSpace.isCompatible(disjSpace));
    for (VarKind kind : {VarKind::Domain, VarKind::Range, VarKind::Symbol}) {
      for (unsigned j = 0, numVars = topSpace.getNumVarKind(kind); j < numVars;
           ++j) {
        Identifier topId = topSpace.getId(kind, j);
        Identifier disjId = disjSpace.getId(kind, j);
        EXPECT_EQ(topId.hasValue(), disjId.hasValue());
        if (topId.hasValue()) {
          EXPECT_EQ(topId, disjId);
        }
      }
    }
  }
}

TEST(PresburgerRelationTest, inverseEmpty) {
  int d0 = 0, d1 = 0, r0 = 0, s0 = 0;
  PresburgerSpace space = PresburgerSpace::getRelationSpace(2, 1, 1);
  space.resetIds();
  space.setId(VarKind::Domain, 0, Identifier(&d0));
  space.setId(VarKind::Domain, 1, Identifier(&d1));
  space.setId(VarKind::Range, 0, Identifier(&r0));
  space.setId(VarKind::Symbol, 0, Identifier(&s0));

  PresburgerRelation emptyRel = PresburgerRelation::getEmpty(space);
  emptyRel.inverse();

  EXPECT_TRUE(emptyRel.isObviouslyEmpty());
  EXPECT_EQ(emptyRel.getNumDomainVars(), 1u);
  EXPECT_EQ(emptyRel.getNumRangeVars(), 2u);
  EXPECT_EQ(emptyRel.getNumSymbolVars(), 1u);
  EXPECT_TRUE(emptyRel.getSpace().isUsingIds());
  EXPECT_EQ(emptyRel.getSpace().getId(VarKind::Domain, 0), Identifier(&r0));
  EXPECT_EQ(emptyRel.getSpace().getId(VarKind::Range, 0), Identifier(&d0));
  EXPECT_EQ(emptyRel.getSpace().getId(VarKind::Range, 1), Identifier(&d1));
  EXPECT_EQ(emptyRel.getSpace().getId(VarKind::Symbol, 0), Identifier(&s0));

  // Empty relation without identifiers also swaps domain and range.
  PresburgerRelation emptyNoIds =
      PresburgerRelation::getEmpty(PresburgerSpace::getRelationSpace(3, 1, 2));
  emptyNoIds.inverse();
  EXPECT_TRUE(emptyNoIds.isObviouslyEmpty());
  EXPECT_EQ(emptyNoIds.getNumDomainVars(), 1u);
  EXPECT_EQ(emptyNoIds.getNumRangeVars(), 3u);
  EXPECT_EQ(emptyNoIds.getNumSymbolVars(), 2u);
  EXPECT_FALSE(emptyNoIds.getSpace().isUsingIds());
}

TEST(PresburgerRelationTest, mergeAndAlignSymbols) {
  int d0 = 0, r0 = 0, symM = 0, symN = 0, symK = 0;

  // Reordered and missing symbols with independent locals across disjuncts.
  IntegerRelation disjA0 =
      parseRelationFromSet("(x, y)[M, N] : (y - x - M == 0, x - 2 * (x "
                           "floordiv 2) == 0)",
                           1);
  IntegerRelation disjA1 =
      parseRelationFromSet("(x, y)[M, N] : (y - x - N == 0)", 1);
  PresburgerRelation relA(disjA0);
  relA.unionInPlace(disjA1);
  PresburgerSpace spaceA = PresburgerSpace::getRelationSpace(1, 1, 2);
  spaceA.resetIds();
  spaceA.setId(VarKind::Domain, 0, Identifier(&d0));
  spaceA.setId(VarKind::Range, 0, Identifier(&r0));
  spaceA.setId(VarKind::Symbol, 0, Identifier(&symM));
  spaceA.setId(VarKind::Symbol, 1, Identifier(&symN));
  relA.setSpace(spaceA);

  IntegerRelation disjB0 =
      parseRelationFromSet("(x, y)[N, K, M] : (y - x - N - K == 0)", 1);
  PresburgerRelation relB(disjB0);
  PresburgerSpace spaceB = PresburgerSpace::getRelationSpace(1, 1, 3);
  spaceB.resetIds();
  spaceB.setId(VarKind::Domain, 0, Identifier(&d0));
  spaceB.setId(VarKind::Range, 0, Identifier(&r0));
  spaceB.setId(VarKind::Symbol, 0, Identifier(&symN));
  spaceB.setId(VarKind::Symbol, 1, Identifier(&symK));
  spaceB.setId(VarKind::Symbol, 2, Identifier(&symM));
  relB.setSpace(spaceB);

  unsigned localsA0Before = relA.getDisjunct(0).getNumLocalVars();
  unsigned localsA1Before = relA.getDisjunct(1).getNumLocalVars();
  EXPECT_GT(localsA0Before, 0u);
  EXPECT_EQ(localsA1Before, 0u);

  relA.mergeAndAlignSymbols(relB);

  expectSpacesAlignedWithIds(relA);
  expectSpacesAlignedWithIds(relB);
  EXPECT_EQ(relA.getNumSymbolVars(), 3u);
  EXPECT_EQ(relB.getNumSymbolVars(), 3u);
  EXPECT_EQ(relA.getSpace().getId(VarKind::Symbol, 0), Identifier(&symM));
  EXPECT_EQ(relA.getSpace().getId(VarKind::Symbol, 1), Identifier(&symN));
  EXPECT_EQ(relA.getSpace().getId(VarKind::Symbol, 2), Identifier(&symK));
  EXPECT_TRUE(relA.getSpace().isAligned(relB.getSpace(), VarKind::Symbol));
  EXPECT_EQ(relA.getDisjunct(0).getNumLocalVars(), localsA0Before);
  EXPECT_EQ(relA.getDisjunct(1).getNumLocalVars(), localsA1Before);

  // Verify points under aligned symbol order [M, N, K].
  // relA: y = x + M (even x) or y = x + N. For x=2, M=3, N=5, K=7 -> y=5 or 7.
  EXPECT_TRUE(relA.containsPoint({2, 5, 3, 5, 7}));
  EXPECT_TRUE(relA.containsPoint({2, 7, 3, 5, 7}));
  EXPECT_FALSE(relA.containsPoint({2, 9, 3, 5, 7}));
  // relB: y = x + N + K. For x=2, M=3, N=5, K=7 -> y = 14.
  EXPECT_TRUE(relB.containsPoint({2, 14, 3, 5, 7}));
  EXPECT_FALSE(relB.containsPoint({2, 12, 3, 5, 7}));

  // Distinct symbol IDs with the same count must not be equated.
  PresburgerRelation relM = parsePresburgerRelationFromPresburgerSet(
      {"(x, y)[M] : (y - x - M == 0)"}, 1);
  PresburgerSpace spaceM = PresburgerSpace::getRelationSpace(1, 1, 1);
  spaceM.resetIds();
  spaceM.setId(VarKind::Symbol, 0, Identifier(&symM));
  relM.setSpace(spaceM);

  PresburgerRelation relN = parsePresburgerRelationFromPresburgerSet(
      {"(x, y)[N] : (y - x - N == 0)"}, 1);
  PresburgerSpace spaceN = PresburgerSpace::getRelationSpace(1, 1, 1);
  spaceN.resetIds();
  spaceN.setId(VarKind::Symbol, 0, Identifier(&symN));
  relN.setSpace(spaceN);

  relM.mergeAndAlignSymbols(relN);
  expectSpacesAlignedWithIds(relM);
  expectSpacesAlignedWithIds(relN);
  EXPECT_EQ(relM.getNumSymbolVars(), 2u);
  EXPECT_EQ(relN.getNumSymbolVars(), 2u);
  EXPECT_EQ(relM.getSpace().getId(VarKind::Symbol, 0), Identifier(&symM));
  EXPECT_EQ(relM.getSpace().getId(VarKind::Symbol, 1), Identifier(&symN));
  EXPECT_TRUE(relM.containsPoint({1, 4, 3, 10}));
  EXPECT_TRUE(relN.containsPoint({1, 11, 3, 10}));

  // Empty relation aligned with a non-empty relation.
  PresburgerSpace emptySpace = PresburgerSpace::getRelationSpace(1, 1, 1);
  emptySpace.resetIds();
  emptySpace.setId(VarKind::Symbol, 0, Identifier(&symK));
  PresburgerRelation emptyRel = PresburgerRelation::getEmpty(emptySpace);
  emptyRel.mergeAndAlignSymbols(relM);
  EXPECT_TRUE(emptyRel.isObviouslyEmpty());
  EXPECT_EQ(emptyRel.getNumSymbolVars(), 3u);
  EXPECT_EQ(emptyRel.getSpace().getId(VarKind::Symbol, 0), Identifier(&symK));
  EXPECT_EQ(emptyRel.getSpace().getId(VarKind::Symbol, 1), Identifier(&symM));
  EXPECT_EQ(emptyRel.getSpace().getId(VarKind::Symbol, 2), Identifier(&symN));
  expectSpacesAlignedWithIds(relM);

  // Zero-dimensional relations with anonymous and named symbols.
  PresburgerSpace zeroA = PresburgerSpace::getRelationSpace(0, 0, 1);
  zeroA.resetIds();
  PresburgerRelation relZeroA = PresburgerRelation::getUniverse(zeroA);
  PresburgerSpace zeroB = PresburgerSpace::getRelationSpace(0, 0, 1);
  zeroB.resetIds();
  zeroB.setId(VarKind::Symbol, 0, Identifier(&symM));
  PresburgerRelation relZeroB = PresburgerRelation::getUniverse(zeroB);
  relZeroA.mergeAndAlignSymbols(relZeroB);
  EXPECT_EQ(relZeroA.getNumSymbolVars(), 2u);
  EXPECT_EQ(relZeroB.getNumSymbolVars(), 2u);
  EXPECT_FALSE(relZeroA.getSpace().getId(VarKind::Symbol, 0).hasValue());
  EXPECT_EQ(relZeroA.getSpace().getId(VarKind::Symbol, 1), Identifier(&symM));
  expectSpacesAlignedWithIds(relZeroA);
  expectSpacesAlignedWithIds(relZeroB);
}

TEST(PresburgerRelationTest, mergeAndCompose) {
  int idI = 0, idA = 0, idJ = 0, symM = 0, symN = 0;

  // 1. Reordered symbols [M, N] vs [N, M] and direction (other: i->a,
  // this: a->j => result: i->j).
  PresburgerRelation other = parsePresburgerRelationFromPresburgerSet(
      {"(i, a)[M, N] : (a - i - M == 0, i - 2 * (i floordiv 2) == 0)",
       "(i, a)[M, N] : (a - i - N == 0)"},
      1);
  PresburgerSpace otherSpace = PresburgerSpace::getRelationSpace(1, 1, 2);
  otherSpace.resetIds();
  otherSpace.setId(VarKind::Domain, 0, Identifier(&idI));
  otherSpace.setId(VarKind::Range, 0, Identifier(&idA));
  otherSpace.setId(VarKind::Symbol, 0, Identifier(&symM));
  otherSpace.setId(VarKind::Symbol, 1, Identifier(&symN));
  other.setSpace(otherSpace);

  PresburgerRelation target = parsePresburgerRelationFromPresburgerSet(
      {"(a, j)[N, M] : (j - a - 2 * N == 0)"}, 1);
  PresburgerSpace targetSpace = PresburgerSpace::getRelationSpace(1, 1, 2);
  targetSpace.resetIds();
  targetSpace.setId(VarKind::Domain, 0, Identifier(&idA));
  targetSpace.setId(VarKind::Range, 0, Identifier(&idJ));
  targetSpace.setId(VarKind::Symbol, 0, Identifier(&symN));
  targetSpace.setId(VarKind::Symbol, 1, Identifier(&symM));
  target.setSpace(targetSpace);

  // Naive positional compose equates M with N and produces a different result.
  PresburgerRelation positional = other;
  positional.compose(target);

  PresburgerRelation aligned = target;
  aligned.mergeAndCompose(other);

  expectSpacesAlignedWithIds(aligned);
  EXPECT_EQ(aligned.getSpace().getId(VarKind::Domain, 0), Identifier(&idI));
  EXPECT_EQ(aligned.getSpace().getId(VarKind::Range, 0), Identifier(&idJ));
  EXPECT_EQ(aligned.getSpace().getId(VarKind::Symbol, 0), Identifier(&symN));
  EXPECT_EQ(aligned.getSpace().getId(VarKind::Symbol, 1), Identifier(&symM));

  // Result under [N, M]: j = i + M + 2N (for even i) or j = i + 3N.
  PresburgerRelation expected = parsePresburgerRelationFromPresburgerSet(
      {"(i, j)[N, M] : (j - i - M - 2 * N == 0, i - 2 * (i floordiv 2) == 0)",
       "(i, j)[N, M] : (j - i - 3 * N == 0)"},
      1);
  EXPECT_TRUE(aligned.isEqual(expected));
  // Under positional compose (ignoring IDs), symbols [M, N] are falsely
  // matched with [N, M]: for odd i=1, sym0=10, sym1=1, positional gives
  // j = 1 + 1 + 2*10 = 22 whereas aligned (N=10, M=1) gives j = 1 + 3*10 = 31.
  EXPECT_FALSE(positional.isEqual(expected));

  // 2. Distinct symbol IDs with same count: [M] and [N] stay distinct [M, N].
  PresburgerRelation relOnlyN = parsePresburgerRelationFromPresburgerSet(
      {"(i, a)[N] : (a - i - N == 0)"}, 1);
  PresburgerSpace spaceOnlyN = PresburgerSpace::getRelationSpace(1, 1, 1);
  spaceOnlyN.resetIds();
  spaceOnlyN.setId(VarKind::Domain, 0, Identifier(&idI));
  spaceOnlyN.setId(VarKind::Range, 0, Identifier(&idA));
  spaceOnlyN.setId(VarKind::Symbol, 0, Identifier(&symN));
  relOnlyN.setSpace(spaceOnlyN);

  PresburgerRelation relOnlyM = parsePresburgerRelationFromPresburgerSet(
      {"(a, j)[M] : (j - a - M == 0)"}, 1);
  PresburgerSpace spaceOnlyM = PresburgerSpace::getRelationSpace(1, 1, 1);
  spaceOnlyM.resetIds();
  spaceOnlyM.setId(VarKind::Domain, 0, Identifier(&idA));
  spaceOnlyM.setId(VarKind::Range, 0, Identifier(&idJ));
  spaceOnlyM.setId(VarKind::Symbol, 0, Identifier(&symM));
  relOnlyM.setSpace(spaceOnlyM);

  relOnlyM.mergeAndCompose(relOnlyN);
  expectSpacesAlignedWithIds(relOnlyM);
  EXPECT_EQ(relOnlyM.getNumSymbolVars(), 2u);
  EXPECT_EQ(relOnlyM.getSpace().getId(VarKind::Symbol, 0), Identifier(&symM));
  EXPECT_EQ(relOnlyM.getSpace().getId(VarKind::Symbol, 1), Identifier(&symN));
  PresburgerRelation expectedMN = parsePresburgerRelationFromPresburgerSet(
      {"(i, j)[M, N] : (j - i - M - N == 0)"}, 1);
  EXPECT_TRUE(relOnlyM.isEqual(expectedMN));

  // 3. Empty relation preserves domain/range/symbol IDs.
  PresburgerRelation emptyTarget = PresburgerRelation::getEmpty(spaceOnlyM);
  emptyTarget.mergeAndCompose(relOnlyN);
  EXPECT_TRUE(emptyTarget.isObviouslyEmpty());
  EXPECT_EQ(emptyTarget.getNumDomainVars(), 1u);
  EXPECT_EQ(emptyTarget.getNumRangeVars(), 1u);
  EXPECT_EQ(emptyTarget.getNumSymbolVars(), 2u);
  EXPECT_EQ(emptyTarget.getSpace().getId(VarKind::Domain, 0), Identifier(&idI));
  EXPECT_EQ(emptyTarget.getSpace().getId(VarKind::Range, 0), Identifier(&idJ));
  EXPECT_EQ(emptyTarget.getSpace().getId(VarKind::Symbol, 0),
            Identifier(&symM));
  EXPECT_EQ(emptyTarget.getSpace().getId(VarKind::Symbol, 1),
            Identifier(&symN));

  // 4. Zero-dimensional relations with distinct symbols.
  PresburgerSpace zeroSpaceM = PresburgerSpace::getRelationSpace(0, 0, 1);
  zeroSpaceM.resetIds();
  zeroSpaceM.setId(VarKind::Symbol, 0, Identifier(&symM));
  IntegerRelation zeroRelM(zeroSpaceM);
  zeroRelM.addInequality({1, 0}); // M >= 0
  PresburgerRelation zeroM(zeroRelM);

  PresburgerSpace zeroSpaceN = PresburgerSpace::getRelationSpace(0, 0, 1);
  zeroSpaceN.resetIds();
  zeroSpaceN.setId(VarKind::Symbol, 0, Identifier(&symN));
  IntegerRelation zeroRelN(zeroSpaceN);
  zeroRelN.addInequality({1, -1}); // N - 1 >= 0
  PresburgerRelation zeroN(zeroRelN);

  zeroM.mergeAndCompose(zeroN);
  expectSpacesAlignedWithIds(zeroM);
  EXPECT_EQ(zeroM.getNumDomainVars(), 0u);
  EXPECT_EQ(zeroM.getNumRangeVars(), 0u);
  EXPECT_EQ(zeroM.getNumSymbolVars(), 2u);
  EXPECT_TRUE(zeroM.containsPoint(ArrayRef<int64_t>{0, 1}));
  EXPECT_FALSE(zeroM.containsPoint(ArrayRef<int64_t>{0, 0}));
  EXPECT_FALSE(zeroM.containsPoint(ArrayRef<int64_t>{-1, 1}));

  // 5. Without identifiers, follow positional compose convention.
  PresburgerSpace noIdSpace = PresburgerSpace::getRelationSpace(1, 1, 1);
  PresburgerRelation noIdOther = parsePresburgerRelationFromPresburgerSet(
      {"(i, a)[N] : (a - i - N == 0)"}, 1);
  noIdOther.setSpace(noIdSpace);
  PresburgerRelation noIdTarget = parsePresburgerRelationFromPresburgerSet(
      {"(a, j)[N] : (j - a - 2 * N == 0)"}, 1);
  noIdTarget.setSpace(noIdSpace);
  PresburgerRelation expectedNoId = noIdOther;
  expectedNoId.compose(noIdTarget);

  noIdTarget.mergeAndCompose(noIdOther);
  EXPECT_FALSE(noIdTarget.getSpace().isUsingIds());
  EXPECT_FALSE(noIdTarget.getDisjunct(0).getSpace().isUsingIds());
  EXPECT_TRUE(noIdTarget.isEqual(expectedNoId));
}
