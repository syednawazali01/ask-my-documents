import { Module } from '@nestjs/common';
import { GeminiModule } from '../gemini/gemini.module.js';
import { VectorStoreModule } from '../vector-store/vector-store.module.js';
import { AskController } from './ask.controller.js';
import { AskService } from './ask.service.js';

@Module({
  imports: [GeminiModule, VectorStoreModule],
  controllers: [AskController],
  providers: [AskService],
})
export class AskModule {}
