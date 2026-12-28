import 'reflect-metadata';
import { Logger, ValidationPipe } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { NestFactory } from '@nestjs/core';
import { AppModule } from './app.module.js';
import { AllExceptionsFilter } from './common/http-exception.filter.js';
import { EnvironmentVariables } from './config/env.validation.js';

async function bootstrap(): Promise<void> {
  const app = await NestFactory.create(AppModule);
  const configService = app.get(ConfigService<EnvironmentVariables, true>);

  const port = configService.get('PORT', { infer: true });
  const frontendOrigin = configService.get('FRONTEND_ORIGIN', { infer: true });

  // Prefix all backend routes with /api (e.g., GET /api/health).
  app.setGlobalPrefix('api');

  // Allow requests from the React dev server.
  app.enableCors({
    origin: frontendOrigin,
    methods: ['GET', 'POST', 'DELETE'],
  });

  // Automatically validate incoming request bodies using class-validator DTOs.
  app.useGlobalPipes(
    new ValidationPipe({
      whitelist: true, // Strip unknown properties
      forbidNonWhitelisted: true, // Reject requests with unexpected fields
      transform: true, // Convert plain JSON to DTO class instances
    }),
  );

  // Format all errors into a consistent, safe JSON shape.
  app.useGlobalFilters(new AllExceptionsFilter());

  await app.listen(port);
  Logger.log(`Backend listening on http://localhost:${port}/api`, 'Bootstrap');
}

void bootstrap();
