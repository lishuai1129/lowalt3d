// Optional local screenshot checks. Images always go into the stage's result folder.
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const root = path.resolve(__dirname, '../..');
const results = path.resolve(process.env.LOWALT3D_RESULTS || path.join(root, 'outputs'));
const edge = process.env.EDGE_PATH || path.join(
  process.env['ProgramFiles(x86)'] || 'C:/Program Files (x86)',
  'Microsoft', 'Edge', 'Application', 'msedge.exe'
);
const bundledNode = path.join(os.homedir(), '.cache', 'codex-runtimes', 'codex-primary-runtime', 'dependencies', 'node');
const { chromium } = require(require.resolve('playwright', { paths: [root, bundledNode] }));
const launchOptions = { headless: true };
if (process.env.EDGE_PATH || fs.existsSync(edge)) launchOptions.executablePath = edge;

function useOutput(folder) {
  const out = path.join(results, folder);
  fs.mkdirSync(path.join(out, 'work'), {recursive: true});
  process.chdir(out);
}
module.exports = {chromium, launchOptions, useOutput};
