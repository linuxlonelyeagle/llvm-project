add_mlir_dialect_library(MLIRAffineAnalysis
  AffineAnalysis.cpp
  AffineStructures.cpp
  AffineValueAnalysis.cpp
  LoopAnalysis.cpp
  NestedMatcher.cpp
  PiecewiseAccess.cpp
  Utils.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/Affine

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRAnalysisBase
  MLIRAnalysisPresburger
  MLIRCallInterfaces
  MLIRControlFlowInterfaces
  MLIRDialectUtils
  MLIRInferTypeOpInterface
  MLIRSideEffectInterfaces
  MLIRPresburger
  MLIRSCFDialect
  )
