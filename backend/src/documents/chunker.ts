export interface ChunkOptions {
  chunkSize: number;
  chunkOverlap: number;
}

export interface TextChunk {
  chunkIndex: number;
  content: string;
  startOffset: number;
  endOffset: number;
}

/**
 * Splits normalized document text into overlapping character chunks.
 * Tries to end each chunk at a natural boundary (paragraph, newline, sentence, or space)
 * inside the last 20% of the window so words are rarely cut in half.
 */
export function chunkText(text: string, options: ChunkOptions): TextChunk[] {
  const { chunkSize, chunkOverlap } = options;

  if (!Number.isInteger(chunkSize) || chunkSize <= 0) {
    throw new Error('chunkSize must be a positive integer.');
  }
  if (
    !Number.isInteger(chunkOverlap) ||
    chunkOverlap < 0 ||
    chunkOverlap >= chunkSize
  ) {
    throw new Error('chunkOverlap must be >= 0 and smaller than chunkSize.');
  }

  const normalized = text.replace(/\r\n?/g, '\n').trim();
  if (normalized.length === 0) {
    return [];
  }

  const chunks: TextChunk[] = [];
  let start = 0;
  let chunkIndex = 0;

  while (start < normalized.length) {
    let end = Math.min(start + chunkSize, normalized.length);

    if (end < normalized.length) {
      const searchFloor = start + Math.floor(chunkSize * 0.8);
      const boundary = findNaturalBoundary(normalized, searchFloor, end);
      if (boundary > start) {
        end = boundary;
      }
    }

    const rawSlice = normalized.slice(start, end);
    const trimmed = rawSlice.trim();

    if (trimmed.length > 0) {
      const leadingTrim = rawSlice.indexOf(trimmed);
      chunks.push({
        chunkIndex,
        content: trimmed,
        startOffset: start + leadingTrim,
        endOffset: start + leadingTrim + trimmed.length,
      });
      chunkIndex += 1;
    }

    if (end >= normalized.length) {
      break;
    }

    // Advance with overlap while guaranteeing forward progress.
    const nextStart = end - chunkOverlap;
    start = nextStart > start ? nextStart : end;
  }

  return chunks;
}

function findNaturalBoundary(
  text: string,
  searchFloor: number,
  maxEnd: number,
): number {
  const window = text.slice(searchFloor, maxEnd);
  const candidates = ['\n\n', '\n', '. ', '? ', '! ', ' '];

  for (const sep of candidates) {
    const idx = window.lastIndexOf(sep);
    if (idx !== -1) {
      return searchFloor + idx + sep.length;
    }
  }

  return maxEnd;
}
