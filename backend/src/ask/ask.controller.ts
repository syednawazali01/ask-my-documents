import { Body, Controller, HttpCode, HttpStatus, Post } from '@nestjs/common';
import { AskService } from './ask.service.js';
import { AskQuestionDto } from './dto/ask-question.dto.js';

@Controller('ask')
export class AskController {
  constructor(private readonly askService: AskService) {}

  @Post()
  @HttpCode(HttpStatus.OK)
  ask(@Body() dto: AskQuestionDto) {
    return this.askService.ask(dto.question);
  }
}
