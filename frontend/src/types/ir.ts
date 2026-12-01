// Convenience aliases over the generated contract types.
import type { ArchIR as GenArchIR, Diagnostic as GenDiag, Edge as GenEdge, Node as GenNode, ParamValue as GenPV,
  TrainingRecipe as GenRecipe } from "./generated";

export type ArchIR = GenArchIR;
export type IRNode = GenNode;
export type IREdge = GenEdge;
export type Diagnostic = GenDiag;
export type ParamValue = GenPV;
export type Recipe = GenRecipe;
export type {
  EditPatch, UpdateParamOp, InsertBlockOnEdgeOp, DeleteBlockOp, ReorderContainerOp, VerificationReport,
  VerificationDeltas, FileDiff, StageResult,
} from "./generated";
