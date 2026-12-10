import js from '@eslint/js';
import tseslint from 'typescript-eslint';
import reactHooks from 'eslint-plugin-react-hooks';
import globals from 'globals';

// Honest-copy rule (CLAUDE.md hard rule 2): no win or profit guarantees in code or UI text.
const BANNED =
  '/\\b(always win|guaranteed (profit|win)|beat the casino|risk-free|can.t lose|sure thing)\\b/i';
const honestCopy = [
  'error',
  ...['Literal[value=', 'JSXText[value=', 'TemplateElement[value.raw='].map((sel) => ({
    selector: `${sel}${BANNED}]`,
    message: 'Honest-copy rule: no win or profit guarantees (see CLAUDE.md hard rule 2).',
  })),
];

export default tseslint.config(
  {
    ignores: [
      '**/dist/**',
      '**/node_modules/**',
      '**/coverage/**',
      '**/playwright-report/**',
      '**/test-results/**',
      '**/dev-dist/**',
      '**/dist-artifact/**',
    ],
  },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    languageOptions: { globals: { ...globals.browser, ...globals.node } },
    rules: {
      '@typescript-eslint/no-unused-vars': [
        'error',
        { argsIgnorePattern: '^_', varsIgnorePattern: '^_' },
      ],
      'no-restricted-syntax': honestCopy,
    },
  },
  {
    files: ['packages/engine/src/**/*.ts'],
    languageOptions: { globals: {} },
    rules: {
      'no-restricted-globals': ['error', 'window', 'document', 'localStorage', 'navigator'],
    },
  },
  {
    files: ['apps/web/src/**/*.{ts,tsx}'],
    plugins: { 'react-hooks': reactHooks },
    rules: {
      'react-hooks/rules-of-hooks': 'error',
      'react-hooks/exhaustive-deps': 'warn',
    },
  },
  {
    // The rule's own pattern, and tests that check copy for banned phrases.
    files: ['eslint.config.js', '**/test/**', '**/e2e/**', '**/*.test.ts', '**/*.test.tsx'],
    rules: { 'no-restricted-syntax': 'off' },
  },
);
