import { describe, it, expect } from 'vitest';
import { z } from 'zod';
import { TransformationPipeline } from '../src/engine/transformationPipeline.js';
import { Transformer } from '../src/transformers/transformer.js';

const UserSchema = z.object({
  name: z.string().min(1),
  age: z.number().positive(),
  role: z.string(),
});

type UserRecord = z.infer<typeof UserSchema>;

class NameFormatter implements Transformer<UserRecord> {
  readonly name = 'NameFormatter';
  transform(record: UserRecord): UserRecord {
    return { ...record, name: record.name.trim().toUpperCase() };
  }
}

class AgeParser implements Transformer<UserRecord> {
  readonly name = 'AgeParser';
  transform(record: UserRecord): UserRecord {
    return { ...record, age: Number(record.age) };
  }
}

class BrokenTransformer implements Transformer<UserRecord> {
  readonly name = 'BrokenTransformer';
  transform(): UserRecord {
    throw new Error('Database connection failed in transformer');
  }
}

describe('TransformationPipeline', () => {
  const pipeline = new TransformationPipeline<UserRecord>();
  const transformers: Transformer<UserRecord>[] = [new NameFormatter(), new AgeParser()];

  it('should process record through sequential transformers and validate output', async () => {
    const rawInput = { name: '  john doe ', age: 30 as any, role: 'developer' };
    const result = await pipeline.processRecord(rawInput, transformers, UserSchema);

    expect(result.success).toBe(true);
    expect(result.record).toEqual({
      name: 'JOHN DOE',
      age: 30,
      role: 'developer',
    });
  });

  it('should reject records that fail post-transformation Zod validation', async () => {
    const invalidInput = { name: '', age: -5 as any, role: 'developer' };
    const result = await pipeline.processRecord(invalidInput, transformers, UserSchema);

    expect(result.success).toBe(false);
    expect(result.error).toContain('Validation failed');
  });

  it('should catch transformer runtime exceptions safely without throwing', async () => {
    const result = await pipeline.processRecord(
      { name: 'Alice', age: 25, role: 'admin' },
      [new BrokenTransformer()],
      UserSchema
    );

    expect(result.success).toBe(false);
    expect(result.error).toContain('Database connection failed in transformer');
  });
});
