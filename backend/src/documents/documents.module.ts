import { Module } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { MulterModule } from '@nestjs/platform-express';
import { memoryStorage } from 'multer';
import { EnvironmentVariables } from '../config/env.validation.js';
import { GeminiModule } from '../gemini/gemini.module.js';
import { VectorStoreModule } from '../vector-store/vector-store.module.js';
import { DocumentsController } from './documents.controller.js';
import { DocumentsService } from './documents.service.js';

@Module({
  imports: [
    GeminiModule,
    VectorStoreModule,
    MulterModule.registerAsync({
      inject: [ConfigService],
      useFactory: (
        configService: ConfigService<EnvironmentVariables, true>,
      ) => ({
        storage: memoryStorage(),
        limits: {
          fileSize: configService.get('MAX_FILE_SIZE_BYTES', { infer: true }),
          files: 1,
        },
      }),
    }),
  ],
  controllers: [DocumentsController],
  providers: [DocumentsService],
})
export class DocumentsModule {}
