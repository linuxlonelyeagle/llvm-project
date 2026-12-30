//===- AffineValueAnalysis.h - SSA value definition analysis ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This header declares AffineValueAnalysis, an SSA-value-centered constraint
// and piecewise min/max definition analysis built on FlatAffineValueConstraints
// and PresburgerSet/PresburgerRelation.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_AFFINE_ANALYSIS_AFFINEVALUEANALYSIS_H
#define MLIR_DIALECT_AFFINE_ANALYSIS_AFFINEVALUEANALYSIS_H

#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
class Operation;

namespace presburger {
class PresburgerRelation;
class PresburgerSet;
} // namespace presburger

namespace affine {
class AffineIfOp;
class AffineValueMap;

/// Budget limits for piecewise min/max collection and branch expansion.
struct AffineValueAnalysisOptions {
  /// Maximum number of distinct affine.min/max SSA values registered.
  unsigned maxMinMaxOps = 16;

  /// Maximum number of non-empty disjuncts produced by expansion.
  unsigned maxBranches = 64;

  /// Maximum number of branch states evaluated during expansion.
  unsigned maxNodes = 256;

  /// Maximum recursion depth when traversing nested value definitions.
  unsigned maxTraversalDepth = 16;
};

/// Adds single-polyhedron loop domain constraints for `op` (`AffineForOp` or
/// `AffineParallelOp`) to `domain`, expanding conjunctive and proven-convex
/// `affine.min`/`affine.max` bounds while preserving existing variables and
/// leaving `domain` unchanged on failure.
LogicalResult addAffineLoopDomain(FlatAffineValueConstraints &domain,
                                  Operation *op);

/// Adds `ifOp` constraints to `domain` after composing `affine.apply` operands,
/// failing without mutating `domain` if any dimension operand is neither an
/// induction variable nor already present in `domain`.
LogicalResult addAffineIfDomain(FlatAffineValueConstraints &domain,
                                AffineIfOp ifOp);

/// Tracks SSA value definitions (IVs, symbols, composed affine.apply, and
/// non-symbolic affine.min/affine.max ops) over a shared
/// FlatAffineValueConstraints base domain and expands registered min/max
/// definitions on demand into disjoint polyhedral pieces.
///
/// Active piecewise definitions share a single constraint column and split
/// across loop bounds, affine.if conditions, and access subscripts. Convex
/// loop-bound min/max values eliminated by polarity projection are removed from
/// the base constraints and re-registered on demand if later referenced by an
/// affine.if or access. Independent analyses (such as separate source and
/// destination accesses) use separate instances and materialize temporary
/// definition columns as local variables.
class AffineValueAnalysis {
public:
  using Options = AffineValueAnalysisOptions;

  /// Constructs an analysis seeded from an existing `domain`. Newly registered
  /// non-min/max values must already exist in `domain` or be valid symbols.
  explicit AffineValueAnalysis(const FlatAffineValueConstraints &domain,
                               Options options = Options{});

  /// Creates an analysis initialized with the loop induction variables of
  /// `ops` (AffineForOp, AffineParallelOp, AffineIfOp) and adds their domain
  /// constraints. Callers must provide the complete enclosing loop list;
  /// references to unknown IVs fail conservatively. Returns failure if any op
  /// is unsupported on the piecewise path (e.g., non-unit step or `accessOp`
  /// inside an affine.if else region) or if constraint construction fails.
  static FailureOr<AffineValueAnalysis>
  createForOps(ArrayRef<Operation *> ops, Operation *accessOp = nullptr,
               Options options = Options{});

  /// Registers the values and their non-symbolic affine.min/max definitions
  /// once in dependency order. If any value fails, the entire batch is rolled
  /// back.
  LogicalResult registerValues(ValueRange values);

  /// Expands all registered min/max definitions into disjoint
  /// FlatAffineValueConstraints branches with deterministic tie-breaking,
  /// pruning empty branches early.
  LogicalResult
  expand(SmallVectorImpl<FlatAffineValueConstraints> &branches) const;

  /// Materializes the iteration domain as a PresburgerSet, converting
  /// temporary min/max definition columns to existential local variables and
  /// preserving visible SSA identifiers even when the result is empty.
  LogicalResult buildDomainSet(presburger::PresburgerSet &domain) const;

  /// Registers any additional values needed by `accessValueMap` into this
  /// instance, expands registered min/max definitions, and materializes the
  /// access relation as a PresburgerRelation with temporary definition columns
  /// converted to existential local variables. On failure during registration,
  /// this instance is left unchanged.
  LogicalResult buildAccessRelation(const AffineValueMap &accessValueMap,
                                    presburger::PresburgerRelation &rel);

  /// Materializes the piecewise function graph `[IVs] -> [value]` as a
  /// PresburgerRelation over the current domain without mutating this
  /// instance, composing any affine.apply definitions, registering needed
  /// symbols or min/max values on a temporary copy, and hiding temporary
  /// definition columns as existential local variables.
  LogicalResult getValueRelation(Value value,
                                 presburger::PresburgerRelation &rel) const;

  /// Returns the base constraint system before piecewise branch expansion.
  const FlatAffineValueConstraints &getBaseConstraints() const {
    return baseCst;
  }

  /// Returns the number of registered piecewise min/max definitions.
  unsigned getNumMinMaxDefs() const { return minMaxDefs.size(); }

  /// Returns true if any non-symbolic affine.min/affine.max definition was
  /// encountered, including loop bounds eliminated by polarity projection.
  bool hasProcessedMinMax() const { return sawMinMaxDef; }

private:
  /// Precomposed definition of a registered non-symbolic affine.min/max op.
  struct MinMaxDef {
    Value value;
    AffineMap map;
    SmallVector<Value, 2> operands;

    /// Returns true if the registered value is defined by affine.max.
    bool isMax() const;
  };

  friend LogicalResult addAffineLoopDomain(FlatAffineValueConstraints &domain,
                                           Operation *op);

  static LogicalResult collectValueDefs(FlatAffineValueConstraints &cst,
                                        Value val,
                                        SmallVectorImpl<MinMaxDef> &defs,
                                        unsigned maxDefs, unsigned maxDepth,
                                        unsigned depth, bool allowOuterLoopIVs);
  static LogicalResult collectLoopBoundDefs(FlatAffineValueConstraints &cst,
                                            Operation *op,
                                            SmallVectorImpl<MinMaxDef> &defs,
                                            unsigned maxDefs, unsigned maxDepth,
                                            bool allowOuterLoopIVs);
  static LogicalResult
  eliminateConvexDefsByPolarity(FlatAffineValueConstraints &cst,
                                SmallVectorImpl<MinMaxDef> &defs);

  /// Recursively expand each min/max definition by selecting one candidate
  /// at a time and discarding infeasible branches.
  ///
  /// With `piecewiseOptions`, assign ties to the first matching candidate
  /// to keep branches disjoint. Otherwise, allow overlapping branches so
  /// that a single branch may cover the entire domain.
  static LogicalResult
  expandMinMaxDefs(const FlatAffineValueConstraints &constraints,
                   ArrayRef<MinMaxDef> defs, const Options *piecewiseOptions,
                   unsigned &visitedNodes,
                   SmallVectorImpl<FlatAffineValueConstraints> &branches);

  LogicalResult addAffineLoopOpDomain(Operation *op);
  LogicalResult addAffineIfOpDomain(AffineIfOp ifOp);
  LogicalResult addAffineOpDomain(Operation *op, Operation *accessOp);
  void convertTempVarsToLocals(presburger::IntegerRelation &rel) const;
  presburger::PresburgerSpace getVisibleDomainSpace() const;

  FlatAffineValueConstraints baseCst;
  SmallVector<MinMaxDef, 4> minMaxDefs;
  Options options;
  bool sawMinMaxDef = false;
};
} // namespace affine
} // namespace mlir

#endif // MLIR_DIALECT_AFFINE_ANALYSIS_AFFINEVALUEANALYSIS_H
