import { useState, type FormEvent, type KeyboardEvent } from 'react';
import type { AskReason, AskResponse } from '../types';

interface AskPanelProps {
  hasDocuments: boolean;
  hasMismatch: boolean;
  disabled: boolean;
  isAsking: boolean;
  askError: string | null;
  result: AskResponse | null;
  onAsk: (question: string) => Promise<void>;
}

const MAX_QUESTION_LENGTH = 1000;

export function AskPanel({
  hasDocuments,
  hasMismatch,
  disabled,
  isAsking,
  askError,
  result,
  onAsk,
}: AskPanelProps) {
  const [question, setQuestion] = useState('');
  const [localError, setLocalError] = useState<string | null>(null);

  async function submitQuestion() {
    const trimmed = question.trim();
    if (!trimmed) {
      setLocalError('Please enter a question.');
      return;
    }
    if (trimmed.length > MAX_QUESTION_LENGTH) {
      setLocalError(`Question cannot exceed ${MAX_QUESTION_LENGTH} characters.`);
      return;
    }
    setLocalError(null);
    await onAsk(trimmed);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (disabled) return;
    await submitQuestion();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      event.preventDefault();
      if (!disabled) {
        void submitQuestion();
      }
    }
  }

  const displayedError = localError ?? askError;

  return (
    <section className="card ask-card" aria-labelledby="ask-heading">
      <h2 id="ask-heading">Ask a Question</h2>
      <p className="muted small">
        Answers come only from your uploaded documents. If the answer isn&apos;t
        there, the app replies &ldquo;I don&apos;t know based on the uploaded
        documents.&rdquo;
      </p>

      <form className="ask-form" onSubmit={handleSubmit} noValidate>
        <label htmlFor="question-input" className="field-label">
          Your question
        </label>
        <textarea
          id="question-input"
          rows={3}
          maxLength={MAX_QUESTION_LENGTH}
          value={question}
          onChange={(e) => {
            setQuestion(e.target.value);
            if (localError) setLocalError(null);
          }}
          onKeyDown={handleKeyDown}
          placeholder="Example: What is the late return fine?"
          disabled={disabled}
          className="question-input"
        />

        <div className="ask-actions">
          <span className="muted small">
            {question.length}/{MAX_QUESTION_LENGTH} · Ctrl+Enter to ask
          </span>
          <button
            type="submit"
            className="btn btn-primary"
            disabled={disabled || hasMismatch || question.trim().length === 0}
          >
            {isAsking ? 'Searching documents…' : 'Ask'}
          </button>
        </div>
      </form>

      {displayedError && (
        <div className="alert alert-error" role="alert">
          {displayedError}
        </div>
      )}

      {isAsking && (
        <div className="status-box" role="status" aria-live="polite">
          Embedding your question, searching chunks, and generating an answer…
        </div>
      )}

      {!isAsking && !result && !displayedError && (
        <div className="empty-state">
          {hasDocuments ? (
            <p>Ask anything about your indexed documents to see grounded answers and sources.</p>
          ) : (
            <p>Upload at least one document on the left to get started.</p>
          )}
        </div>
      )}

      {!isAsking && result && (
        <div className="answer-section" aria-live="polite">
          <div
            className={`answer-box ${
              result.answered ? 'answer-found' : 'answer-unknown'
            }`}
          >
            <div className="answer-header">
              <span
                className={`status-pill ${
                  result.answered ? 'pill-success' : 'pill-warning'
                }`}
              >
                {result.answered ? 'Grounded Answer' : "I don't know"}
              </span>
              <span className="muted small">
                {describeReason(result.reason)} · model: {result.model}
              </span>
            </div>

            <p className="answer-text">{result.answer}</p>

            <p className="muted small retrieval-stats">
              Top similarity:{' '}
              {result.retrieval.topScore === null
                ? 'n/a'
                : result.retrieval.topScore.toFixed(4)}{' '}
              · threshold: {result.retrieval.similarityThreshold} · top-K:{' '}
              {result.retrieval.topK}
            </p>
          </div>

          <div className="sources-section">
            <h3>
              Sources ({result.sources.length})
            </h3>
            {result.sources.length === 0 ? (
              <p className="muted small">
                No document chunks met the similarity threshold.
              </p>
            ) : (
              <ul className="source-list">
                {result.sources.map((source, index) => (
                  <li key={source.id} className="source-item">
                    <details open={index === 0}>
                      <summary className="source-summary">
                        <span className="source-title">
                          #{index + 1} · {source.filename} (chunk{' '}
                          {source.chunkIndex})
                        </span>
                        <span className="score-badge">
                          score {source.score.toFixed(4)}
                        </span>
                      </summary>
                      <pre className="source-text">{source.content}</pre>
                    </details>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

function describeReason(reason: AskReason): string {
  switch (reason) {
    case 'answered':
      return 'Supported by retrieved sources';
    case 'empty_store':
      return 'No documents indexed yet';
    case 'no_relevant_chunks':
      return 'No chunks passed similarity threshold';
    case 'insufficient_context':
      return 'Retrieved chunks did not contain the answer';
  }
}
