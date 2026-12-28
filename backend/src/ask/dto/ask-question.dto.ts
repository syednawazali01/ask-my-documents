import { Transform } from 'class-transformer';
import { IsNotEmpty, IsString, MaxLength } from 'class-validator';

export const MAX_QUESTION_LENGTH = 1000;

export class AskQuestionDto {
  @Transform(({ value }: { value: unknown }) =>
    typeof value === 'string' ? value.trim() : value,
  )
  @IsString({ message: 'Question must be a string.' })
  @IsNotEmpty({ message: 'Question cannot be blank.' })
  @MaxLength(MAX_QUESTION_LENGTH, {
    message: `Question cannot exceed ${MAX_QUESTION_LENGTH} characters.`,
  })
  question: string = '';
}
