import { RuleRegistry } from '../rules/ruleRegistry.js';
import { ValidationRule } from '../rules/ruleInterface.js';

export enum PipelinePhase {
  SCHEMA = 'SCHEMA',
  ENCODING = 'ENCODING',
  METADATA = 'METADATA',
  CONTENT = 'CONTENT',
  PLUGIN = 'PLUGIN',
}

/**
 * ValidationPipeline Subsystem:
 * Manages execution phase sequence (Schema -> Encoding -> Metadata -> Content -> Plugin Rules).
 */
export class ValidationPipeline {
  constructor(private readonly registry: RuleRegistry) {}

  /**
   * Retrieves rules ordered according to the pipeline sequence.
   *
   * @param source Plugin source name
   * @returns Ordered array of ValidationRule instances
   */
  public getOrderedRules(source: string): ValidationRule[] {
    return this.registry.getRulesForSource(source);
  }
}
