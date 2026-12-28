import { Module } from '@nestjs/common';
import { ConfigModule } from '@nestjs/config';
import { AppController } from './app.controller.js';
import { AskModule } from './ask/ask.module.js';
import { validateEnv } from './config/env.validation.js';
import { DocumentsModule } from './documents/documents.module.js';

@Module({
  imports: [
    // Loads backend/.env globally and validates values once at startup.
    ConfigModule.forRoot({
      isGlobal: true,
      validate: validateEnv,
    }),
    DocumentsModule,
    AskModule,
  ],
  controllers: [AppController],
  providers: [],
})
export class AppModule {}
