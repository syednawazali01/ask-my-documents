import {
  Controller,
  Delete,
  Get,
  Param,
  Post,
  UploadedFile,
  UseInterceptors,
} from '@nestjs/common';
import { FileInterceptor } from '@nestjs/platform-express';
import { DocumentsService } from './documents.service.js';

@Controller('documents')
export class DocumentsController {
  constructor(private readonly documentsService: DocumentsService) {}

  @Post('upload')
  @UseInterceptors(FileInterceptor('file'))
  upload(@UploadedFile() file: Express.Multer.File | undefined) {
    return this.documentsService.uploadFile(file);
  }

  @Get()
  list() {
    return this.documentsService.list();
  }

  @Delete(':id')
  remove(@Param('id') id: string) {
    return this.documentsService.deleteById(id);
  }

  @Delete()
  clearAll() {
    return this.documentsService.clearAll();
  }
}
