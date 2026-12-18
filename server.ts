import { spawn, type ChildProcessWithoutNullStreams } from 'child_process';
import express from 'express';
import fs from 'fs';
import path from 'path';
import readline from 'readline';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const PLANTGUARD_DIR = path.resolve(__dirname, 'PlantGuardAI');
const MODEL_DIR = path.join(PLANTGUARD_DIR, 'model');
const VAL_DIR = path.join(PLANTGUARD_DIR, 'dataset', 'val');

function resolvePythonExecutable(): string {
  const venvPython = '/opt/pgvenv/bin/python';
  if (fs.existsSync(venvPython)) {
    return venvPython;
  }
  return process.env.PYTHON_BIN || 'python3';
}

interface PendingJob {
  resolve: (value: any) => void;
  reject: (reason?: any) => void;
  timer: NodeJS.Timeout;
}

class PythonInferenceBridge {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private readyPromise: Promise<void> | null = null;
  private pending = new Map<string, PendingJob>();
  private counter = 0;

  constructor() {
    this.startWorker();
  }

  private startWorker(): void {
    const pythonBin = resolvePythonExecutable();
    const predictScript = path.join(PLANTGUARD_DIR, 'predict.py');

    this.readyPromise = new Promise<void>((resolveReady, rejectReady) => {
      const child = spawn(pythonBin, [predictScript, '--stdio-worker'], {
        cwd: PLANTGUARD_DIR,
        stdio: ['pipe', 'pipe', 'pipe'],
      });
      this.proc = child;

      let settled = false;
      const rl = readline.createInterface({ input: child.stdout });

      rl.on('line', (line) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        let msg: any;
        try {
          msg = JSON.parse(trimmed);
        } catch {
          return;
        }

        if (msg.ready && !settled) {
          settled = true;
          resolveReady();
          return;
        }

        if (msg.id && this.pending.has(msg.id)) {
          const job = this.pending.get(msg.id)!;
          this.pending.delete(msg.id);
          clearTimeout(job.timer);
          job.resolve(msg);
        }
      });

      child.stderr.on('data', (chunk) => {
        const text = chunk.toString().trim();
        if (text && !text.includes('oneDNN') && !text.includes('cpu_feature_guard')) {
          console.error('[Python Worker]', text);
        }
      });

      child.on('exit', (code) => {
        if (!settled) {
          settled = true;
          rejectReady(new Error(`Python inference worker exited early with code ${code}`));
        }
        for (const [id, job] of this.pending.entries()) {
          clearTimeout(job.timer);
          job.reject(new Error('Inference worker terminated unexpectedly.'));
          this.pending.delete(id);
        }
        this.proc = null;
      });
    });
  }

  async predictBase64(imageBase64: string): Promise<any> {
    if (!this.proc || !this.readyPromise) {
      this.startWorker();
    }
    await this.readyPromise;
    if (!this.proc) {
      throw new Error('Python inference worker is unavailable.');
    }

    const id = `req_${++this.counter}_${Date.now()}`;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error('Model inference timed out after 30 seconds.'));
      }, 30000);

      this.pending.set(id, { resolve, reject, timer });
      const payload = JSON.stringify({ id, image_base64: imageBase64 }) + '\n';
      this.proc!.stdin.write(payload);
    });
  }
}

function readJsonSafe(filePath: string): any {
  if (!fs.existsSync(filePath)) return null;
  return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
}

async function createServer() {
  const app = express();
  const bridge = new PythonInferenceBridge();

  app.use(express.json({ limit: '20mb' }));

  app.get('/api/health', (_req, res) => {
    const modelExists = fs.existsSync(path.join(MODEL_DIR, 'plant_model.keras'));
    res.json({ status: 'ok', model_loaded: modelExists });
  });

  app.get('/api/model-info', (_req, res) => {
    const evaluation = readJsonSafe(path.join(MODEL_DIR, 'evaluation_results.json'));
    const trainingHistory = readJsonSafe(path.join(MODEL_DIR, 'training_history.json'));
    const knowledge = readJsonSafe(path.join(PLANTGUARD_DIR, 'disease_knowledge.json'));
    const datasetSummary = readJsonSafe(path.join(PLANTGUARD_DIR, 'dataset', 'dataset_summary.json'));

    res.json({
      evaluation,
      trainingHistory,
      knowledge,
      datasetSummary,
    });
  });

  app.get('/api/samples', (_req, res) => {
    const knowledge = readJsonSafe(path.join(PLANTGUARD_DIR, 'disease_knowledge.json')) || {};
    if (!fs.existsSync(VAL_DIR)) {
      res.json({ samples: [] });
      return;
    }

    const classes = fs.readdirSync(VAL_DIR).filter((name) => {
      const full = path.join(VAL_DIR, name);
      return fs.statSync(full).isDirectory();
    });

    const samples = classes
      .sort()
      .map((cls) => {
        const clsDir = path.join(VAL_DIR, cls);
        const files = fs
          .readdirSync(clsDir)
          .filter((f) => /\.(jpe?g|png)$/i.test(f))
          .sort();
        if (files.length === 0) return null;
        const chosen = files[0];
        const info = knowledge[cls] || {};
        return {
          classId: cls,
          filename: chosen,
          plantName: info.plant_name || cls,
          diseaseName: info.disease_name || cls,
          status: info.status || 'Unknown',
          url: `/api/samples/${encodeURIComponent(cls)}/${encodeURIComponent(chosen)}`,
        };
      })
      .filter(Boolean);

    res.json({ samples });
  });

  app.get('/api/samples/:classId/:filename', (req, res) => {
    const classId = path.basename(req.params.classId);
    const filename = path.basename(req.params.filename);
    const targetPath = path.resolve(VAL_DIR, classId, filename);
    if (!targetPath.startsWith(path.resolve(VAL_DIR)) || !fs.existsSync(targetPath)) {
      res.status(404).json({ error: 'Sample leaf image not found.' });
      return;
    }
    res.sendFile(targetPath);
  });

  app.post('/api/predict', async (req, res) => {
    try {
      const { imageBase64, filename } = req.body || {};
      if (!imageBase64 || typeof imageBase64 !== 'string') {
        res.status(400).json({ error: 'Missing imageBase64 payload.' });
        return;
      }

      const workerResp = await bridge.predictBase64(imageBase64);
      if (!workerResp.ok) {
        const status = workerResp.validation_error ? 400 : 500;
        res.status(status).json({ error: workerResp.error || 'Prediction failed.' });
        return;
      }

      res.json({
        ...workerResp.result,
        filename: typeof filename === 'string' && filename ? filename : 'leaf_upload.jpg',
      });
    } catch (err: any) {
      res.status(500).json({ error: err?.message || 'Unexpected prediction error.' });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`PlantGuard AI server listening on http://0.0.0.0:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start PlantGuard AI server:', err);
  process.exit(1);
});
