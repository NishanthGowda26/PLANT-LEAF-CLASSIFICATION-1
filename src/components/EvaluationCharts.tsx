import React, { useState } from 'react';
import type { EvaluationData, TrainingHistory } from '../types';

interface EvaluationChartsProps {
  evaluation: EvaluationData;
  history: TrainingHistory;
}

function formatShortClass(cls: string): string {
  const [plant, disease] = cls.split('___');
  const cleanDisease = (disease || '').replace(/_/g, ' ');
  return `${plant} · ${cleanDisease}`;
}

export const EvaluationCharts: React.FC<EvaluationChartsProps> = ({ evaluation, history }) => {
  const [hoveredEpoch, setHoveredEpoch] = useState<number | null>(null);

  const epochs = history.accuracy.length;
  const chartW = 540;
  const chartH = 220;
  const padL = 44;
  const padR = 16;
  const padT = 16;
  const padB = 30;
  const innerW = chartW - padL - padR;
  const innerH = chartH - padT - padB;

  const getX = (idx: number) =>
    epochs <= 1 ? padL : padL + (idx / (epochs - 1)) * innerW;

  const getAccY = (val: number) => {
    const clamped = Math.max(0.4, Math.min(1.0, val));
    return padT + ((1.0 - clamped) / 0.6) * innerH;
  };

  const buildPath = (values: number[], yFn: (v: number) => number) =>
    values
      .map((v, i) => `${i === 0 ? 'M' : 'L'} ${getX(i).toFixed(1)} ${yFn(v).toFixed(1)}`)
      .join(' ');

  const trainAccPath = buildPath(history.accuracy, getAccY);
  const valAccPath = buildPath(history.val_accuracy, getAccY);

  const cm = evaluation.confusion_matrix;
  const maxCell = Math.max(1, ...cm.flat());

  return (
    <div className="space-y-8">
      {/* KPI Row */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs font-medium text-slate-500">Validation Accuracy</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {(evaluation.val_accuracy * 100).toFixed(2)}%
          </p>
          <p className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
            {evaluation.val_samples} unseen val images
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs font-medium text-slate-500">Validation Loss</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {evaluation.val_loss.toFixed(4)}
          </p>
          <p className="mt-1 text-xs text-slate-500">Categorical cross-entropy</p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs font-medium text-slate-500">Training Dataset Split</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {evaluation.train_samples} / {evaluation.val_samples}
          </p>
          <p className="mt-1 text-xs text-slate-500">80% train · 20% validation</p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs font-medium text-slate-500">Supported Classes</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {evaluation.num_classes}
          </p>
          <p className="mt-1 text-xs text-slate-500">Apple · Potato · Tomato</p>
        </div>
      </div>

      {/* Training Curve + Confusion Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* SVG Accuracy Curve */}
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                Training &amp; Validation Accuracy
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Epochs 1–6 frozen base · Epochs 7–10 top-20 fine-tuning
              </p>
            </div>
            <div className="flex items-center gap-3 text-xs text-slate-600 shrink-0">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-teal-700 inline-block" /> Train
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-slate-900 border-b border-dashed border-slate-900 inline-block" /> Val
              </span>
            </div>
          </div>

          <div className="relative">
            <svg
              viewBox={`0 0 ${chartW} ${chartH}`}
              className="w-full h-auto overflow-visible"
              role="img"
              aria-label="Training and validation accuracy chart across 10 epochs"
            >
              {/* Grid lines */}
              {[0.4, 0.6, 0.8, 1.0].map((tick) => {
                const y = getAccY(tick);
                return (
                  <g key={tick}>
                    <line
                      x1={padL}
                      x2={chartW - padR}
                      y1={y}
                      y2={y}
                      stroke="#e2e8f0"
                      strokeWidth="1"
                    />
                    <text
                      x={padL - 8}
                      y={y + 4}
                      textAnchor="end"
                      className="fill-slate-400 text-[10px] font-mono"
                    >
                      {Math.round(tick * 100)}%
                    </text>
                  </g>
                );
              })}

              {/* Fine-tune boundary at epoch 6 (index 5) */}
              {epochs >= 6 && (
                <line
                  x1={getX(5.5)}
                  x2={getX(5.5)}
                  y1={padT}
                  y2={chartH - padB}
                  stroke="#cbd5e1"
                  strokeDasharray="3 3"
                  strokeWidth="1"
                />
              )}

              {/* Lines */}
              <path
                d={trainAccPath}
                fill="none"
                stroke="#0f766e"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
              <path
                d={valAccPath}
                fill="none"
                stroke="#0f172a"
                strokeWidth="2.2"
                strokeDasharray="5 3"
                strokeLinecap="round"
              />

              {/* Points & hover targets */}
              {history.accuracy.map((acc, i) => {
                const x = getX(i);
                const yTrain = getAccY(acc);
                const yVal = getAccY(history.val_accuracy[i]);
                return (
                  <g
                    key={i}
                    onMouseEnter={() => setHoveredEpoch(i)}
                    onMouseLeave={() => setHoveredEpoch(null)}
                    className="cursor-crosshair"
                  >
                    <rect
                      x={x - 16}
                      y={padT}
                      width="32"
                      height={innerH}
                      fill="transparent"
                    />
                    <circle cx={x} cy={yTrain} r={hoveredEpoch === i ? 4.5 : 3} fill="#0f766e" />
                    <circle cx={x} cy={yVal} r={hoveredEpoch === i ? 4.5 : 3} fill="#0f172a" />
                    <text
                      x={x}
                      y={chartH - 10}
                      textAnchor="middle"
                      className="fill-slate-500 text-[10px] font-mono"
                    >
                      E{i + 1}
                    </text>
                  </g>
                );
              })}
            </svg>

            <div className="mt-3 pt-3 border-t border-slate-100 flex items-center justify-between text-xs font-mono tabular-nums text-slate-600">
              {hoveredEpoch !== null ? (
                <>
                  <span>Epoch {hoveredEpoch + 1}</span>
                  <span>
                    Train {(history.accuracy[hoveredEpoch] * 100).toFixed(2)}% · Val{' '}
                    {(history.val_accuracy[hoveredEpoch] * 100).toFixed(2)}% · Loss{' '}
                    {history.val_loss[hoveredEpoch].toFixed(4)}
                  </span>
                </>
              ) : (
                <>
                  <span>Hover epoch points for exact metrics</span>
                  <span>Best Val Epoch: 9 (98.89%)</span>
                </>
              )}
            </div>
          </div>
        </div>

        {/* Confusion Matrix */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 overflow-x-auto">
          <div className="mb-4">
            <h3 className="text-base font-semibold text-slate-900">
              Validation Confusion Matrix &amp; Per-Class Metrics
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Rows represent true PlantVillage labels; columns represent predicted labels (30 samples per class).
            </p>
          </div>

          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 text-left font-medium">True Class</th>
                {evaluation.class_names.map((cls, idx) => (
                  <th
                    key={cls}
                    className="py-2 px-1.5 text-center font-mono font-medium"
                    title={formatShortClass(cls)}
                  >
                    C{idx + 1}
                  </th>
                ))}
                <th className="py-2 pl-3 text-right font-medium">Precision</th>
                <th className="py-2 pl-3 text-right font-medium">Recall</th>
                <th className="py-2 pl-3 text-right font-medium">F1</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {evaluation.class_names.map((cls, rIdx) => {
                const metrics = evaluation.classification_report[cls];
                return (
                  <tr key={cls}>
                    <td className="py-2.5 pr-3 text-slate-700 font-medium whitespace-nowrap">
                      <span className="font-mono text-slate-400 mr-1.5">C{rIdx + 1}</span>
                      {formatShortClass(cls)}
                    </td>
                    {cm[rIdx].map((count, cIdx) => {
                      const isDiag = rIdx === cIdx;
                      const intensity = count / maxCell;
                      const bgStyle =
                        count === 0
                          ? 'bg-slate-50 text-slate-300'
                          : isDiag
                          ? 'bg-teal-700 text-white font-semibold'
                          : 'bg-amber-100 text-amber-900 font-semibold';
                      return (
                        <td
                          key={cIdx}
                          className="py-1.5 px-1 text-center font-mono tabular-nums"
                        >
                          <span
                            className={`inline-flex items-center justify-center w-8 h-7 rounded ${bgStyle}`}
                            style={
                              isDiag && count > 0
                                ? { opacity: Math.max(0.75, intensity) }
                                : undefined
                            }
                          >
                            {count}
                          </span>
                        </td>
                      );
                    })}
                    <td className="py-2.5 pl-3 text-right font-mono tabular-nums text-slate-700">
                      {metrics ? (metrics.precision * 100).toFixed(1) + '%' : '—'}
                    </td>
                    <td className="py-2.5 pl-3 text-right font-mono tabular-nums text-slate-700">
                      {metrics ? (metrics.recall * 100).toFixed(1) + '%' : '—'}
                    </td>
                    <td className="py-2.5 pl-3 text-right font-mono tabular-nums text-slate-900 font-medium">
                      {metrics ? (metrics['f1-score'] * 100).toFixed(1) + '%' : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
