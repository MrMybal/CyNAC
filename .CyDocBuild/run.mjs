// SPDX-License-Identifier: MIT
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const root = dirname(fileURLToPath(import.meta.url));
const command = process.argv[2] || 'build';
if (!['build', 'check'].includes(command)) throw new Error('Use build or check.');
const packageRoot = resolve(root, 'node_modules/cydoc');
const info = JSON.parse(readFileSync(resolve(packageRoot, 'package.json'), 'utf8'));
if (info.version !== '0.2.0') throw new Error(`CyDoc 0.2.0 required; found ${info.version}.`);
const result = spawnSync(process.execPath, [resolve(packageRoot, 'tools/cli.mjs'), command, 'cydoc.config.json'], {
  cwd: root,
  stdio: 'inherit'
});
if (result.error) throw result.error;
process.exitCode = result.status ?? 1;
