import path from 'node:path';
import { BadRequestException } from '@nestjs/common';
import { PDFParse } from 'pdf-parse';

const ALLOWED_EXTENSIONS = new Set(['.pdf', '.txt']);
const ALLOWED_PDF_MIME_TYPES = new Set([
  'application/pdf',
  'application/x-pdf',
  'application/octet-stream',
]);
const ALLOWED_TXT_MIME_TYPES = new Set([
  'text/plain',
  'application/octet-stream',
]);

export interface ExtractedDocument {
  extension: '.pdf' | '.txt';
  text: string;
}

/**
 * Validates file type (extension, MIME type, and PDF magic bytes)
 * and extracts plain text from PDF or UTF-8 TXT uploads.
 */
export async function extractTextFromFile(
  buffer: Buffer,
  originalName: string,
  mimeType: string,
): Promise<ExtractedDocument> {
  if (!buffer || buffer.length === 0) {
    throw new BadRequestException('Uploaded file is empty.');
  }

  const ext = path.extname(originalName).toLowerCase();
  if (!ALLOWED_EXTENSIONS.has(ext)) {
    throw new BadRequestException(
      'Only .pdf and .txt files are supported.',
    );
  }

  const normalizedMime = mimeType.toLowerCase();
  let text = '';

  if (ext === '.pdf') {
    if (!ALLOWED_PDF_MIME_TYPES.has(normalizedMime)) {
      throw new BadRequestException(
        `Invalid MIME type "${mimeType}" for a .pdf file.`,
      );
    }
    if (!isPdfBuffer(buffer)) {
      throw new BadRequestException(
        'File has a .pdf extension but does not start with a valid PDF header.',
      );
    }
    text = await parsePdfBuffer(buffer);
  } else {
    if (!ALLOWED_TXT_MIME_TYPES.has(normalizedMime)) {
      throw new BadRequestException(
        `Invalid MIME type "${mimeType}" for a .txt file.`,
      );
    }
    text = buffer.toString('utf8').replace(/^\uFEFF/, '');
  }

  const cleaned = text.replace(/\r\n?/g, '\n').trim();
  if (cleaned.length === 0) {
    throw new BadRequestException(
      ext === '.pdf'
        ? 'No readable text could be extracted from this PDF. Scanned or image-only PDFs are not supported.'
        : 'The uploaded text file does not contain any readable text.',
    );
  }

  return { extension: ext as '.pdf' | '.txt', text: cleaned };
}

function isPdfBuffer(buffer: Buffer): boolean {
  // Valid PDF files begin with the ASCII signature "%PDF-".
  return (
    buffer.length >= 5 &&
    buffer.subarray(0, 5).toString('ascii') === '%PDF-'
  );
}

async function parsePdfBuffer(buffer: Buffer): Promise<string> {
  const parser = new PDFParse({ data: buffer });
  try {
    const result = await parser.getText();
    return result.text;
  } catch (error) {
    const message =
      error instanceof Error ? error.message : 'unreadable PDF structure';
    throw new BadRequestException(`Failed to parse PDF file: ${message}`);
  } finally {
    await parser.destroy();
  }
}
