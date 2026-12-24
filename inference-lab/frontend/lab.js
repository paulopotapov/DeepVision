const { useState: S, useEffect: E } = React;
const names = { torch: 'PyTorch FP32', tree: 'XGBoost', onnx: 'ONNX FP32', fused: 'ONNX fused', int8: 'ONNX INT8', cuda: 'CUDA FP32', half: 'CUDA FP16', ort_gpu: 'ONNX CUDA', trt: 'TensorRT EP', mps: 'Apple MPS FP32', mps_half: 'Apple MPS FP16', coreml: 'Apple CoreML' };
const pages = ['Overview', 'Image analysis', 'Model registry', 'Optimization lab', 'Benchmarks', 'Acceleration', 'Reports', 'Research'];
async function api(url, body) {
    const r = await fetch('/api/' + url, body === undefined ? {} : { method: 'POST', body, headers: typeof body === 'string' ? { 'Content-Type': 'application/json' } : {} });
    const j = await r.json();
    if (!r.ok)
        throw Error(JSON.stringify(j.detail));
    return j;
}
function MapView({ data, input, outside = false }) {
    const ref = React.useRef(null);
    E(() => {
        const c = ref.current, ctx = c.getContext('2d'), im = ctx.createImageData(c.width, c.height);
        data.map.forEach((v, i) => {
            const rgb = outside ? (data.outside[i] ? [244, 114, 48] : [222, 230, 236]) : input ? data.input.slice(i * 3, i * 3 + 3) : [20 + 220 * v ** 3, 32 + 220 * v, 85 + 95 * Math.sin(5 * v)];
            im.data.set([...rgb, 255], 4 * i);
        });
        ctx.putImageData(im, 0, 0);
    }, [data]);
    return React.createElement("div", null,
        React.createElement("h3", null, outside ? 'Outside training range' : input ? 'Band composite' : 'Predicted fraction'),
        React.createElement("canvas", { width: data.width, height: data.height, ref: ref }),
        outside ? 'Orange spectra are unlike the training data' : input ? '660 / 730 / 850 nm · scaled to input maximum' : React.createElement("div", { className: "scale" },
            "0 ",
            React.createElement("span", null, "1")));
}
function Chart({ run }) {
    if (!run)
        return React.createElement("p", null, "No completed benchmark.");
    const rows = run.results, max = Math.max(...rows.map(r => r.p50)), peak = Math.max(...rows.map(r => r.spectra_s));
    return React.createElement("section", null,
        React.createElement("small", null,
            "SYNTHETIC TEST SET \u00B7 BATCH ",
            run.batch,
            " \u00B7 ",
            run.hardware.cpu),
        React.createElement("h2", null, "Engine comparison"),
        React.createElement("div", { className: "scroll" },
            React.createElement("table", null,
                React.createElement("thead", null,
                    React.createElement("tr", null, ['Engine', 'P50 · ms', 'P95', 'P99', 'Spectra / s', 'MAE', 'Max Δ', 'GPU MiB'].map(t => React.createElement("th", { key: t }, t)))),
                React.createElement("tbody", null, rows.map(r => React.createElement("tr", { key: r.engine },
                    React.createElement("td", null, names[r.engine]),
                    React.createElement("td", null,
                        r.p50.toFixed(5),
                        React.createElement("i", { style: { width: 100 * r.p50 / max + '%' } })),
                    React.createElement("td", null, r.p95.toFixed(5)),
                    React.createElement("td", null, r.p99.toFixed(5)),
                    React.createElement("td", null,
                        r.spectra_s.toLocaleString(),
                        React.createElement("i", { style: { width: 100 * r.spectra_s / peak + '%', background: '#6489ef' } })),
                    React.createElement("td", null, r.mae.toFixed(6)),
                    React.createElement("td", null, r.max_delta.toPrecision(3)),
                    React.createElement("td", null, r.device_sample?.used_MiB ?? '—')))))),
        React.createElement("p", null, "Lower latency and MAE are better. Throughput includes preprocessing and clipping."),
        React.createElement("a", { href: '/api/report/' + run.id },
            "\u2193 Raw JSON \u00B7 ",
            run.id.slice(0, 8)));
}
function Tradeoff({ run }) {
    if (!run)
        return null;
    const rows = run.results, ms = Math.max(...rows.map(x => x.p50)), lo = Math.min(...rows.map(x => x.mae)), hi = Math.max(...rows.map(x => x.mae));
    return React.createElement("section", null,
        React.createElement("h2", null, "Latency vs. error"),
        React.createElement("p", null,
            "Median inference time (ms) \u2192 \u00B7 Mean absolute error \u2191 \u00B7 Batch ",
            run.batch),
        React.createElement("svg", { viewBox: "0 0 720 190", width: "100%" },
            [0, .5, 1].map(t => React.createElement("g", { key: t },
                React.createElement("path", { stroke: "#dae1e9", d: 'M90 ' + (150 - 130 * t) + 'h590' }),
                React.createElement("text", { x: "0", y: 155 - 130 * t }, (lo + (hi - lo) * t).toFixed(6)),
                React.createElement("text", { x: 85 + 555 * t, y: "180" }, (ms * t).toFixed(4)))),
            rows.map((r, i) => React.createElement("circle", { key: r.engine, cx: 90 + 570 * r.p50 / ms, cy: 150 - 130 * (r.mae - lo) / (hi - lo || 1), r: 9 - i * .65, fill: "none", stroke: 'hsl(' + i * 67 + ',70%,38%)', strokeWidth: "2" },
                React.createElement("title", null,
                    names[r.engine],
                    " \u00B7 ",
                    r.p50,
                    " ms \u00B7 ",
                    r.mae)))),
        rows.map((r, i) => React.createElement("label", { key: r.engine, style: { color: 'hsl(' + i * 67 + ',70%,38%)' } },
            "\u25CF ",
            names[r.engine])));
}
const kinds = ['torch', 'tree', 'onnx', 'fused', 'int8'];
function verdict(v) {
    const c = v.validations[v.validations.length - 1];
    return !c ? 'Not validated' : c.passed ? 'Passed' : 'Failed';
}
function Registry({ busy, task, runs }) {
    const [d, D] = S(null), [pick, K] = S({}), [note, N] = S(''), [check, C] = S(null);
    const refresh = () => api('registry').then(D);
    E(() => { task('Loading registry', refresh); }, []);
    if (!d)
        return React.createElement("p", null, "Loading registry\u2026");
    const active = d.releases.find(r => r.id === d.active)?.members || {};
    const act = (label, url, body) => task(label, async () => {
        try {
            const j = await api(url, body === undefined ? '' : JSON.stringify(body));
            if (body !== undefined) {
                K({});
                N('');
            }
            return j;
        }
        finally {
            await refresh();
        }
    });
    const chosen = Object.entries(pick).filter(([m, n]) => n);
    const label = v => v.model + ' v' + v.version;
    return React.createElement(React.Fragment, null,
        React.createElement("section", null,
            React.createElement("small", null,
                "ACTIVE RELEASE ",
                d.active ?? '—'),
            React.createElement("h2", null, "Model versions"),
            React.createElement("p", null, "Synthetic training data. A version can be promoted after it passes validation. ONNX variants must be validated against the PyTorch version of the same release, so promote them together when PyTorch changes."),
            React.createElement("div", { className: "scroll" },
                React.createElement("table", null,
                    React.createElement("thead", null,
                        React.createElement("tr", null, ['Promote', 'Version', 'SHA-256', 'Origin', 'Created · UTC', 'Last validation', 'MAE', 'Runs', ''].map((t, i) => React.createElement("th", { key: i }, t)))),
                    React.createElement("tbody", null, kinds.flatMap(m => d.versions.filter(v => v.model === m)).map(v => {
                        const c = v.validations[v.validations.length - 1], on = active[v.model] === v.version;
                        return React.createElement("tr", { key: v.id },
                            React.createElement("td", null, on ? React.createElement("b", { className: "live" }, "Active") : React.createElement("input", { type: "checkbox", "aria-label": 'Select ' + label(v), checked: pick[v.model] === v.version, onChange: () => K({ ...pick, [v.model]: pick[v.model] === v.version ? 0 : v.version }) })),
                            React.createElement("td", null,
                                names[v.model],
                                " v",
                                v.version),
                            React.createElement("td", null,
                                React.createElement("code", { title: v.sha256 }, v.sha256.slice(0, 12))),
                            React.createElement("td", null, v.origin),
                            React.createElement("td", null, v.created.slice(0, 16).replace('T', ' ')),
                            React.createElement("td", { title: c?.detail.error || '' }, verdict(v)),
                            React.createElement("td", null, c?.detail.metrics.mae?.toFixed(6) ?? '—'),
                            React.createElement("td", null, runs.filter(r => [...(r.provenance?.models || []), ...(r.provenance?.outputs || [])].some(x => x.model === v.model && x.version === v.version)).length),
                            React.createElement("td", null,
                                React.createElement("button", { className: "quiet", "aria-label": 'Validate ' + label(v), disabled: !!busy, onClick: () => act('Validating', 'registry/validate/' + v.model + '/' + v.version) }, "Validate")));
                    })))),
            React.createElement("input", { type: "text", className: "note", "aria-label": "Release note", placeholder: "Release note (optional)", maxLength: 200, value: note, onChange: e => N(e.target.value) }),
            React.createElement("button", { disabled: !!busy || !chosen.length, onClick: () => act('Promoting', 'registry/promote', { members: Object.fromEntries(chosen), expected: d.active, note }) }, chosen.length ? 'Promote ' + chosen.map(([m, n]) => m + ' v' + n).join(', ') : 'Select versions to promote')),
        React.createElement("section", null,
            React.createElement("h2", null, "Releases"),
            d.releases.map(r => {
                const same = JSON.stringify(Object.entries(r.members).sort()) === JSON.stringify(Object.entries(active).sort());
                return React.createElement("div", { className: "line release", key: r.id },
                    React.createElement("b", null,
                        "Release ",
                        r.id),
                    " ",
                    r.created.slice(0, 16).replace('T', ' '),
                    " UTC \u00B7 ",
                    r.action,
                    r.source ? ' to release ' + r.source : '',
                    " \u00B7 ",
                    kinds.filter(m => r.members[m]).map(m => m + ' v' + r.members[m]).join(', '),
                    r.note && React.createElement("em", { className: "remark" }, r.note),
                    r.id === d.active ? React.createElement("span", null, "Active") : same ? React.createElement("span", null, "Same models as active") : React.createElement("button", { className: "quiet", "aria-label": 'Roll back to release ' + r.id, disabled: !!busy, onClick: () => act('Rolling back', 'registry/rollback', { release: r.id, expected: d.active }) }, "Roll back"));
            })),
        React.createElement("section", null,
            React.createElement("h2", null, "Datasets"),
            d.datasets.length ? d.datasets.map(x => React.createElement("div", { className: "line", key: x.id },
                React.createElement("b", null,
                    x.name,
                    " v",
                    x.version),
                " ",
                x.detail.rows.toLocaleString(),
                " spectra \u00B7 ",
                x.detail.seed !== undefined ? 'seed ' + x.detail.seed : x.detail.adapter,
                " ",
                React.createElement("code", { title: x.sha256 }, x.sha256.slice(0, 12)))) : React.createElement("p", null, "Datasets are registered by the first experiment that uses them.")),
        React.createElement("section", null,
            React.createElement("h2", null, "Integrity"),
            React.createElement("p", null, "Re-hash every stored model, dataset and source file."),
            React.createElement("button", { disabled: !!busy, onClick: () => task('Verifying', async () => C(await api('registry/verify'))) }, "Verify storage"),
            check && React.createElement("p", { role: check.intact ? 'status' : 'alert' }, check.intact ? 'All stored files match their SHA-256' : check.problems.join('; '))));
}
function Archive({ history, task }) {
    const [open, O] = S(null);
    return React.createElement(React.Fragment, null, history.map(r => React.createElement("div", { key: r.id },
        React.createElement("div", { className: "line" },
            r.date.slice(0, 19),
            " UTC \u00B7 ",
            r.kind,
            " ",
            r.batch || '',
            " \u00B7 ",
            r.status,
            React.createElement("div", { className: "links" },
                React.createElement("button", { className: "quiet", "aria-label": 'Trace ' + r.id.slice(0, 8), onClick: () => open?.id === r.id ? O(null) : task('Tracing', async () => O(await api('trace/' + r.id))) }, "Trace"),
                React.createElement("a", { href: '/api/report/' + r.id }, "\u2193 JSON"),
                r.status === 'passed' && r.provenance && React.createElement("a", { href: '/api/export/' + r.id, download: true }, "\u2193 Reproducible export"))),
        open?.id === r.id && React.createElement("div", { className: "trace" },
            React.createElement("b", null, open.complete ? 'Models, data, processing and environment identified. Stored files intact.' : 'Not fully traceable'),
            open.problems.map(x => React.createElement("p", { key: x }, x)),
            open.provenance?.code && React.createElement("dl", null,
                [['Models used', open.provenance.models], ['Models created', [...open.provenance.outputs, ...(open.provenance.artifacts || []).map(a => ({ name: a.name, sha256: a.sha256 }))]], ['Data', open.provenance.datasets]].filter(([, l]) => l.length).map(([t, l]) => React.createElement(React.Fragment, { key: t },
                    React.createElement("dt", null, t),
                    React.createElement("dd", null, l.map(x => React.createElement("div", { key: (x.model || x.name) + (x.version || '') },
                        x.model || x.name,
                        " ",
                        x.version ? 'v' + x.version : '',
                        " ",
                        React.createElement("code", null, x.sha256)))))),
                React.createElement("dt", null, "Processing"),
                React.createElement("dd", null,
                    open.provenance.processing.name,
                    " ",
                    React.createElement("code", null, open.provenance.processing.sha256)),
                React.createElement("dt", null, "Code"),
                React.createElement("dd", null,
                    React.createElement("code", null, open.provenance.code.sha256),
                    open.provenance.code.commit && React.createElement("div", null,
                        "Commit ",
                        open.provenance.code.commit.slice(0, 12),
                        open.provenance.code.modified ? ' with local changes' : '')),
                React.createElement("dt", null, "Environment"),
                React.createElement("dd", null,
                    open.provenance.environment.cpu,
                    " \u00B7 ",
                    open.provenance.environment.os,
                    " \u00B7 Python ",
                    open.provenance.environment.python,
                    open.provenance.environment.unpinned.length > 0 && React.createElement("div", null,
                        "Differs from requirements.txt: ",
                        open.provenance.environment.unpinned.join(', ')),
                    " ",
                    React.createElement("code", null, open.provenance.environment.sha256)))))));
}
const ink = ['#257de0', '#f47230', '#00b894', '#6a4ce2'];
const families = { tree: 'XGBoost', mlp: 'MLP' };
const pct = v => (100 * v).toFixed(1) + '%';
function Lines({ title, x, series, format, band, unit }) {
    // One measure against a tested setting. Settings are evenly spaced, since they are not on one scale
    const [at, A] = S(null), W = 720, H = 230, l = 52, b = 34, w = W - l - 12, h = H - b - 12;
    const top = Math.max(...series.flatMap(s => s.y)) * 1.08 || 1, px = i => l + w * i / (x.length - 1), py = v => 12 + h * (1 - v / top);
    const inside = band ? x.map((v, i) => v >= band[0] - 1e-3 && v <= band[1] + 1e-3 ? i : -1).filter(i => i >= 0) : [];
    return React.createElement("figure", null,
        React.createElement("figcaption", null, title),
        React.createElement("svg", { viewBox: '0 0 ' + W + ' ' + H, width: "100%", role: "img", "aria-label": title, onMouseLeave: () => A(null), onMouseMove: e => { const r = e.currentTarget.getBoundingClientRect(); A(Math.max(0, Math.min(x.length - 1, Math.round(((e.clientX - r.left) * W / r.width - l) / w * (x.length - 1))))); } },
            inside.length > 0 && React.createElement("rect", { x: px(inside[0]) - 6, y: "12", width: px(inside[inside.length - 1]) - px(inside[0]) + 12, height: h, fill: "#eef3f7" }),
            [0, .5, 1].map(t => React.createElement("g", { key: t },
                React.createElement("path", { stroke: "#dae1e9", d: 'M' + l + ' ' + py(top * t) + 'h' + w }),
                React.createElement("text", { x: "4", y: py(top * t) + 4 }, (top * t).toFixed(3)))),
            x.map((v, i) => React.createElement("text", { key: i, x: px(i), y: H - 12, textAnchor: "middle" }, format(v))),
            at !== null && React.createElement("path", { stroke: "#8aa0b0", d: 'M' + px(at) + ' 12v' + h }),
            series.map(s => React.createElement("g", { key: s.name },
                React.createElement("path", { d: s.y.map((v, i) => (i ? 'L' : 'M') + px(i) + ' ' + py(v)).join(''), fill: "none", stroke: s.colour, strokeWidth: "2" }),
                s.y.map((v, i) => React.createElement("circle", { key: i, cx: px(i), cy: py(v), r: "4.5", fill: s.colour, stroke: "white", strokeWidth: "1.5" }))))),
        React.createElement("div", { className: "legend" },
            series.map(s => React.createElement("label", { key: s.name },
                React.createElement("i", { style: { background: s.colour } }),
                s.name,
                at !== null && React.createElement("b", null,
                    " ",
                    s.y[at].toFixed(4)))),
            React.createElement("small", null, at !== null ? unit + ' ' + format(x[at]) : band ? 'Shaded: trained range' : 'Mean absolute error')));
}
function Residuals({ e, colour }) {
    const [at, A] = S(null), n = e.histogram, top = Math.max(...n), W = 720, H = 190, w = W / 40;
    return React.createElement("figure", null,
        React.createElement("figcaption", null,
            "Residuals \u00B7 prediction minus label \u00B7 ",
            e.source,
            " on ",
            e.target),
        React.createElement("svg", { viewBox: '0 0 ' + W + ' ' + H, width: "100%", role: "img", "aria-label": "Residual histogram", onMouseLeave: () => A(null) },
            n.map((v, i) => React.createElement("g", { key: i, onMouseEnter: () => A(i) },
                React.createElement("rect", { x: i * w, y: "0", width: w, height: "160", fill: "transparent" }),
                React.createElement("rect", { x: i * w + 1, y: 160 - 150 * v / top, width: w - 2, height: 150 * v / top, rx: "2", fill: colour }))),
            React.createElement("path", { stroke: "#8aa0b0", d: 'M0 160h' + W }),
            React.createElement("path", { stroke: "#142c41", strokeDasharray: "4 4", d: 'M' + W / 2 + ' 4v156' }),
            [-1, -.5, 0, .5, 1].map(v => React.createElement("text", { key: v, x: W * (v + 1) / 2, y: "180", textAnchor: v === -1 ? 'start' : v === 1 ? 'end' : 'middle' }, v))),
        React.createElement("div", { className: "legend" },
            React.createElement("small", null, at === null ? 'Bias ' + e.bias.toFixed(4) + ' · standard deviation ' + e.residual_sd.toFixed(4) + ' · middle 90% from ' + e.residual_quantiles.p05.toFixed(3) + ' to ' + e.residual_quantiles.p95.toFixed(3) : n[at] + ' of ' + e.n + ' spectra between ' + (at * .05 - 1).toFixed(2) + ' and ' + (at * .05 - .95).toFixed(2))));
}
function StudyView({ r }) {
    const [family, F] = S('tree'), [matched, M] = S(false), [pick, K] = S('');
    const s = r.study.results, sources = s.sources.map(x => x.name), colour = n => ink[sources.indexOf(n)];
    const rows = s.evaluations.filter(e => e.family === family);
    const targets = [...sources, ...r.study.external], cell = (a, t) => rows.find(e => e.source === a && e.target === t && e.matched === (matched && a !== t && sources.includes(t)));
    const [a, t] = pick ? pick.split('|') : [sources[0], sources[0]], chosen = cell(a, t);
    const topics = [...new Set(s.findings.map(f => f.topic))];
    const parameters = [...new Set(s.sweeps.map(w => w.parameter))];
    return React.createElement(React.Fragment, null,
        React.createElement("section", null,
            React.createElement("small", null,
                "STUDY ",
                r.id.slice(0, 8),
                " \u00B7 ",
                r.date.slice(0, 16).replace('T', ' '),
                " UTC"),
            React.createElement("h2", null, "Error by training source and evaluation set"),
            React.createElement("select", { "aria-label": "Model family", value: family, onChange: e => F(e.target.value) }, Object.entries(families).map(([k, v]) => React.createElement("option", { key: k, value: k }, v))),
            React.createElement("label", null,
                React.createElement("input", { type: "checkbox", checked: matched, onChange: () => M(!matched) }),
                "Match mean band intensities between sources"),
            React.createElement("div", { className: "scroll" },
                React.createElement("table", { className: "matrix" },
                    React.createElement("thead", null,
                        React.createElement("tr", null,
                            React.createElement("th", null, "Trained on"),
                            targets.map(t => React.createElement("th", { key: t },
                                t,
                                React.createElement("br", null),
                                sources.includes(t) ? 'test split' : 'external')))),
                    React.createElement("tbody", null, sources.map(a => React.createElement("tr", { key: a },
                        React.createElement("td", null, a),
                        targets.map(t => { const e = cell(a, t); return React.createElement("td", { key: t },
                            React.createElement("button", { className: 'cell' + (a + '|' + t === (pick || sources[0] + '|' + sources[0]) ? ' chosen' : ''), "aria-label": a + ' on ' + t, onClick: () => K(a + '|' + t) },
                                e.mae === undefined ? 'No labels' : React.createElement(React.Fragment, null,
                                    React.createElement("b", null, e.mae.toFixed(4)),
                                    React.createElement("span", null, e.gain_ci[0] > 0 ? '▲ better than constant' : e.gain_ci[1] < 0 ? '▼ worse than constant' : '= no better than constant')),
                                React.createElement("span", null,
                                    pct(e.outside),
                                    " outside range"))); })))))),
            React.createElement("p", null, "Mean absolute error of the saturation fraction. The constant is the median training label. Outside range is the share of spectra unlike the training data. Select a cell for details."),
            chosen && React.createElement(React.Fragment, null,
                React.createElement("h3", null,
                    a,
                    " on ",
                    t,
                    chosen.matched ? ', matched bands' : ''),
                React.createElement("div", { className: "facts" }, Object.entries(chosen.mae === undefined ? { Spectra: chosen.n, 'Outside range': pct(chosen.outside) } : { MAE: chosen.mae.toFixed(4) + ' (' + chosen.mae_ci.map(v => v.toFixed(4)).join('–') + ')', RMSE: chosen.rmse.toFixed(4), Bias: chosen.bias.toFixed(4) + ' (' + chosen.bias_ci.map(v => v.toFixed(4)).join(' to ') + ')', 'R²': chosen.r2 === null ? '—' : chosen.r2.toFixed(3), 'Constant MAE': chosen.baseline_mae.toFixed(4), ['Coverage, target ' + pct(r.study.protocol.interval)]: pct(chosen.coverage), 'Interval width': chosen.width.toFixed(3), Spectra: chosen.n }).map(([k, v]) => React.createElement("div", { key: k },
                    React.createElement("small", null, k),
                    React.createElement("strong", null, v)))),
                chosen.mae !== undefined && React.createElement(Residuals, { e: chosen, colour: colour(a) }))),
        React.createElement("section", null,
            React.createElement("h2", null, "Sensitivity"),
            React.createElement(Lines, { title: "Error against band noise, on each source's own test split", unit: "Noise", x: s.noise[0].levels, format: v => (100 * v).toFixed(1).replace('.0', '') + '%', series: s.noise.filter(n => n.family === family).map(n => ({ name: n.source, colour: colour(n.source), y: n.results.map(q => q.mae) })) }),
            parameters.map(p => { const w = s.sweeps.find(q => q.parameter === p && q.family === family); return React.createElement(Lines, { key: p, title: 'Error against ' + { depth: 'optical depth', power: 'scattering slope', absorption: 'absorption scale' }[p] + ' · analytic simulator', unit: p, x: w.values, format: v => String(v), band: w.trained, series: [{ name: w.source, colour: colour(w.source), y: w.results.map(q => q.mae) }] }); }),
            React.createElement("details", null,
                React.createElement("summary", null, "Error by quartile of each recorded parameter"),
                React.createElement("div", { className: "scroll" },
                    React.createElement("table", null,
                        React.createElement("thead", null,
                            React.createElement("tr", null, ['Source', 'Parameter', 'Q1', 'Q2', 'Q3', 'Q4', 'Rank correlation', 'p'].map(h => React.createElement("th", { key: h }, h)))),
                        React.createElement("tbody", null, s.strata.filter(q => q.family === family).map(q => React.createElement("tr", { key: q.source + q.parameter },
                            React.createElement("td", null, q.source),
                            React.createElement("td", null, q.parameter),
                            q.mae.map((v, i) => React.createElement("td", { key: i }, v.toFixed(4))),
                            React.createElement("td", null, q.rank === null ? '—' : q.rank.toFixed(3)),
                            React.createElement("td", null, q.p === null ? '—' : q.p < .0001 ? '<0.0001' : q.p.toFixed(4))))))))),
        React.createElement("section", null,
            React.createElement("h2", null, "Conclusions"),
            React.createElement("p", null,
                "Derived from the numbers above by fixed rules. \"Not supported\" means that the data do not show it. They apply to simulated spectra only and say nothing about patients. ",
                r.provenance.artifacts.length,
                " models of this study are recorded as candidates, and no release can contain them."),
            topics.map(x => { const l = s.findings.filter(f => f.topic === x); return React.createElement("details", { key: x },
                React.createElement("summary", null,
                    x,
                    " \u00B7 ",
                    l.filter(f => f.supported).length,
                    " of ",
                    l.length,
                    " supported"),
                l.map((f, i) => React.createElement("p", { key: i },
                    React.createElement("b", { className: f.supported ? 'live' : 'no' }, f.supported ? '✓ Supported' : '✕ Not supported'),
                    " ",
                    f.text))); }),
            React.createElement("div", { className: "links" },
                React.createElement("a", { href: '/api/report/' + r.id }, "\u2193 JSON"),
                React.createElement("a", { href: '/api/export/' + r.id, download: true }, "\u2193 Reproducible export")),
            React.createElement("p", null, "The export contains the datasets. Check their authorization before you share it.")));
}
function Research({ busy, task, history }) {
    const [d, D] = S(null), [role, R] = S({}), [id, I] = S(''), [open, O] = S(null), [file, H] = S(null), [f, F] = S({ name: '', kind: 'simulated', source: '', authorization: '', non_patient: false });
    const refresh = () => api('research').then(D);
    E(() => { task('Loading research', refresh); }, []);
    const studies = history.filter(r => r.kind === 'study' && r.status === 'passed').sort((a, b) => b.date.localeCompare(a.date)), current = id || studies[0]?.id;
    E(() => { if (current && open?.id !== current) {
        O(null);
        api('report/' + current).then(O).catch(() => O(null));
    } }, [current]);
    if (!d)
        return React.createElement("p", null, "Loading research\u2026");
    const latest = [...new Map(d.datasets.map(x => [x.name, x])).values()];
    const rows = latest.some(x => x.name === d.generated) ? latest : [{ name: d.generated, detail: { kind: 'simulated', labeled: true, source: 'Generated by the first study' } }, ...latest];
    const names = v => rows.filter(x => role[x.name] === v).map(x => ({ name: x.name }));
    const set = (k, v) => F({ ...f, [k]: v });
    return React.createElement(React.Fragment, null,
        React.createElement("section", null,
            React.createElement("h2", null, "Research datasets"),
            React.createElement("p", null, "Training sources are split by physical sample into training, validation, calibration and test. External sets are only evaluated. A study stops if they share a sample or a spectrum."),
            React.createElement("div", { className: "scroll" },
                React.createElement("table", null,
                    React.createElement("thead", null,
                        React.createElement("tr", null, ['Use in study', 'Dataset', 'Kind', 'Spectra', 'Samples', 'Labels', 'Source'].map(h => React.createElement("th", { key: h }, h)))),
                    React.createElement("tbody", null, rows.map(x => React.createElement("tr", { key: x.name },
                        React.createElement("td", null,
                            React.createElement("select", { "aria-label": 'Use ' + x.name, value: role[x.name] || '', onChange: e => R({ ...role, [x.name]: e.target.value }) },
                                React.createElement("option", { value: "" }, "Not used"),
                                x.detail.labeled && React.createElement("option", { value: "train" }, "Training source"),
                                React.createElement("option", { value: "external" }, "External set"))),
                        React.createElement("td", null,
                            x.name,
                            " ",
                            x.version ? 'v' + x.version : ''),
                        React.createElement("td", null, x.detail.kind),
                        React.createElement("td", null, x.detail.rows?.toLocaleString() ?? '—'),
                        React.createElement("td", null, x.detail.samples?.toLocaleString() ?? '—'),
                        React.createElement("td", null, x.detail.labeled ? 'Saturation' : 'None'),
                        React.createElement("td", { className: "wrap", title: x.detail.authorization }, x.detail.source)))))),
            React.createElement("button", { disabled: !!busy || !names('train').length || names('train').length > 4 || names('external').length > 8, onClick: () => task('Running study', async () => { const r = await api('research/study', JSON.stringify({ train: names('train'), external: names('external') })); await refresh(); if (r.status === 'passed') {
                    O(null);
                    I(r.id);
                } return r; }) }, "Run study"),
            React.createElement("p", null, "Trains ten models per source on this computer. Up to four training sources and eight external sets.")),
        React.createElement("section", null,
            React.createElement("h2", null, "Import spectra"),
            React.createElement("p", null, "CSV with the header r660, r730, r850 and optional sto2, group and numeric parameters, or an RGB PNG or TIFF that holds the three bands. Give repeated measurements of one sample the same group. 4 MiB maximum. MCX and PMCX folders are imported from the command line, as the README explains."),
            React.createElement("input", { type: "file", "aria-label": "Spectra file", accept: ".csv,.png,.tif,.tiff", onChange: e => H(e.target.files[0]) }),
            React.createElement("div", { className: "form" },
                React.createElement("input", { type: "text", "aria-label": "Dataset name", placeholder: "Name, for example phantom-a", value: f.name, onChange: e => set('name', e.target.value) }),
                React.createElement("select", { "aria-label": "Kind of data", value: f.kind, onChange: e => set('kind', e.target.value) }, ['simulated', 'phantom', 'measured'].map(k => React.createElement("option", { key: k }, k))),
                React.createElement("input", { type: "text", "aria-label": "Source", placeholder: "Source of the data", value: f.source, onChange: e => set('source', e.target.value) }),
                React.createElement("input", { type: "text", "aria-label": "Authorization", placeholder: "Why you may use them", value: f.authorization, onChange: e => set('authorization', e.target.value) })),
            React.createElement("label", null,
                React.createElement("input", { type: "checkbox", checked: f.non_patient, onChange: e => set('non_patient', e.target.checked) }),
                "These data contain no patient data"),
            React.createElement("button", { disabled: !!busy || !file || !f.name || !f.source || !f.authorization || !f.non_patient, onClick: () => task('Importing', async () => { await api('research/import?' + new URLSearchParams({ ...f, non_patient: String(f.non_patient), fmt: /\.csv$/i.test(file.name) ? 'csv' : 'image' }), file); await refresh(); }) }, "Import")),
        studies.length > 0 && React.createElement(React.Fragment, null,
            "Study ",
            React.createElement("select", { "aria-label": "Study", value: current, onChange: e => I(e.target.value) }, studies.map(r => React.createElement("option", { key: r.id, value: r.id },
                r.date.slice(0, 16).replace('T', ' '),
                " UTC \u00B7 ",
                r.study.train.join(', '))))),
        open && open.id === current ? React.createElement(StudyView, { key: open.id, r: open }) : current && React.createElement("p", null, "Loading study\u2026"));
}
const share = ['pre', 'inference', 'post'], shareInk = ['#257de0', '#f47230', '#00b894'], mid = l => [...l].sort((a, b) => a - b)[l.length >> 1];
function Measured({ r }) {
    const a = r.acceleration, [batch, A] = S(4096), i = a.protocol.batches.indexOf(batch), ran = a.engines.filter(e => e.batches), failed = a.engines.filter(e => e.error);
    const verdict = (e, o) => { const c = a.comparisons.find(c => c.engine === e && c.reference === o && c.batch === batch); return c ? (c.verdict === 'no clear difference' ? '= no clear difference' : (c.verdict === 'faster' ? '▲ ' : '▼ ') + c.ratio.toFixed(2) + '×') : '—'; };
    const best = e => a.comparisons.find(c => c.engine === e && c.reference !== 'torch' && c.batch === batch)?.reference;
    return React.createElement(React.Fragment, null,
        React.createElement("section", null,
            React.createElement("small", null,
                "MEASUREMENT ",
                r.id.slice(0, 8),
                " \u00B7 ",
                r.date.slice(0, 16).replace('T', ' '),
                " UTC \u00B7 ",
                r.hardware.gpu?.device || r.hardware.cpu),
            React.createElement("h2", null, "Latency and equivalence"),
            React.createElement("select", { "aria-label": "Measured batch", value: batch, onChange: e => A(+e.target.value) }, a.protocol.batches.map(b => React.createElement("option", { key: b, value: b },
                b.toLocaleString(),
                " spectra"))),
            React.createElement("div", { className: "scroll" },
                React.createElement("table", null,
                    React.createElement("thead", null,
                        React.createElement("tr", null, ['Engine', 'P50 · ms', 'P95', 'P99', 'Spectra / s', 'Max Δ', 'Limit', 'Whole path vs. PyTorch', 'vs. fastest CPU, one thread'].map(h => React.createElement("th", { key: h }, h)))),
                    React.createElement("tbody", null, ran.map(e => { const b = e.batches[i]; return React.createElement("tr", { key: e.engine },
                        React.createElement("td", null, names[e.engine]),
                        React.createElement("td", null, b.p50.toFixed(4)),
                        React.createElement("td", null, b.p95.toFixed(4)),
                        React.createElement("td", null, b.p99.toFixed(4)),
                        React.createElement("td", null, b.spectra_s.toLocaleString()),
                        React.createElement("td", null, e.equivalent === null ? '—' : b.max_delta.toPrecision(2)),
                        React.createElement("td", null, e.equivalent === null ? 'Other model' : a.limits[e.engine]),
                        React.createElement("td", null, verdict(e.engine, 'torch')),
                        React.createElement("td", null, best(e.engine) ? verdict(e.engine, best(e.engine)) : '—')); })))),
            failed.map(e => React.createElement("p", { key: e.engine },
                React.createElement("b", { className: "no" },
                    names[e.engine],
                    " not validated"),
                " ",
                e.error)),
            React.createElement("p", null,
                "Faster or slower is stated only if every one of ",
                a.protocol.processes,
                " separate processes agrees. CPU engines use one thread here, so also compare the thread table below. P50, P95 and P99 cover inference with transfers. Synthetic spectra."),
            React.createElement("h3", null, "Where the time goes"),
            ran.map(e => { const b = e.batches[i]; return React.createElement("div", { className: "stage", key: e.engine },
                React.createElement("span", null, names[e.engine]),
                React.createElement("div", null, share.map((s, j) => React.createElement("i", { key: s, title: s + ' ' + pct(b.share[s]), style: { width: 100 * b.share[s] + '%', background: shareInk[j] } }))),
                React.createElement("small", null,
                    "at most ",
                    b.ceiling.toFixed(1),
                    "\u00D7 faster")); }),
            React.createElement("div", { className: "legend" },
                ['Preprocessing', 'Inference and transfers', 'Output checks'].map((n, j) => React.createElement("label", { key: n },
                    React.createElement("i", { style: { background: shareInk[j] } }),
                    n)),
                React.createElement("small", null, "The limit on the right is what instant inference would give"))),
        React.createElement("section", null,
            React.createElement("h2", null, "Cold start, memory and precision"),
            React.createElement("div", { className: "scroll" },
                React.createElement("table", null,
                    React.createElement("thead", null,
                        React.createElement("tr", null, ['Engine', 'Process start · ms', 'Model load', 'First inference', 'Warm P50', 'Memory growth · MiB', 'Device · MiB', 'Δ MAE', 'Max Δ, whole input domain'].map(h => React.createElement("th", { key: h }, h)))),
                    React.createElement("tbody", null, ran.map(e => React.createElement("tr", { key: e.engine },
                        React.createElement("td", null, names[e.engine]),
                        React.createElement("td", null, mid(e.cold.import_ms).toFixed(0)),
                        React.createElement("td", null, mid(e.cold.load_ms).toFixed(2)),
                        React.createElement("td", null, mid(e.cold.first_ms).toFixed(2)),
                        React.createElement("td", null, e.batches[a.protocol.batches.indexOf(a.protocol.cold_batch)].p50.toFixed(2)),
                        React.createElement("td", null, mid(e.memory.map(m => m.growth)).toFixed(0)),
                        React.createElement("td", null, e.device_memory ? (e.device_memory.peak ?? e.device_memory.current).toFixed(1) : '—'),
                        React.createElement("td", null, e.metrics.mae_change.toExponential(1)),
                        React.createElement("td", null, e.equivalent === null ? '—' : e.domain_delta.toPrecision(2))))))),
            React.createElement("p", null,
                "Process start loads every library and is the same work for all engines. First inference and warm P50 use ",
                a.protocol.cold_batch.toLocaleString(),
                " spectra. The input domain covers every ratio between the bands, far beyond the training range.",
                ran.some(e => e.engine === 'int8' && e.domain_delta > a.limits.int8) && ' ONNX INT8 is only close to PyTorch near its training range. Do not use it for spectra marked as outside.'),
            a.engines[0].half_on_cpu && React.createElement("p", null,
                "FP16 arithmetic changes the PyTorch output by at most ",
                a.engines[0].half_on_cpu.metrics.max_delta.toPrecision(2),
                " on the test set and ",
                a.engines[0].half_on_cpu.domain_delta.toPrecision(2),
                " on the whole domain. This was computed on the CPU and says nothing about speed."),
            a.sweep?.rows && React.createElement("details", null,
                React.createElement("summary", null, "ONNX graph optimization and threads"),
                React.createElement("div", { className: "scroll" },
                    React.createElement("table", null,
                        React.createElement("thead", null,
                            React.createElement("tr", null, ['Graph optimization', 'Threads', 'Batch', 'Median · ms', 'Range of medians', 'Max Δ'].map(h => React.createElement("th", { key: h }, h)))),
                        React.createElement("tbody", null, a.sweep.rows.map(s => React.createElement("tr", { key: s.level + s.threads + s.batch },
                            React.createElement("td", null, s.level.replace('ORT_', '').replace('ENABLE_', '').replace('_ALL', '').toLowerCase()),
                            React.createElement("td", null, s.threads),
                            React.createElement("td", null, s.batch.toLocaleString()),
                            React.createElement("td", null, mid(s.medians).toFixed(3)),
                            React.createElement("td", null,
                                Math.min(...s.medians).toFixed(3),
                                "\u2013",
                                Math.max(...s.medians).toFixed(3)),
                            React.createElement("td", null, s.max_delta.toPrecision(2)))))))),
            React.createElement("div", { className: "links" },
                React.createElement("a", { href: '/api/report/' + r.id }, "\u2193 JSON"),
                React.createElement("a", { href: '/api/export/' + r.id, download: true }, "\u2193 Reproducible export"))));
}
function Acceleration({ s, busy, task, history }) {
    const h = s.hardware, runs = history.filter(r => r.kind === 'acceleration' && r.status === 'passed').sort((a, b) => b.date.localeCompare(a.date)), [id, I] = S(''), [open, O] = S(null), current = id || runs[0]?.id;
    E(() => { if (current && open?.id !== current) {
        O(null);
        api('report/' + current).then(O).catch(() => O(null));
    } }, [current]);
    const reason = (k, m) => m.state === 'validated' ? (m.certificate ? 'Measured ' + m.certificate.date.slice(0, 16).replace('T', ' ') + ' UTC' : 'Reference platform, covered by the automated tests') : m.state === 'unavailable' ? 'Not supported by this computer' : m.certificate?.error || 'Not measured under the current conditions';
    return React.createElement(React.Fragment, null,
        React.createElement("section", null,
            React.createElement("h2", null, "Engines on this computer"),
            React.createElement("p", null, "An accelerated engine is experimental until it is measured here and matches PyTorch. Image analysis offers validated engines only. A change of driver, package, model or engine code makes it experimental again."),
            React.createElement("div", { className: "scroll" },
                React.createElement("table", null,
                    React.createElement("thead", null,
                        React.createElement("tr", null, ['Engine', 'Device', 'State', ''].map((t, i) => React.createElement("th", { key: i }, t)))),
                    React.createElement("tbody", null, Object.entries(s.models).map(([k, m]) => React.createElement("tr", { key: k },
                        React.createElement("td", null, names[k]),
                        React.createElement("td", null, ['mps', 'mps_half', 'coreml'].includes(k) ? 'Apple' : m.accelerated ? 'NVIDIA' : 'CPU'),
                        React.createElement("td", null,
                            React.createElement("b", { className: m.state === 'validated' ? 'live' : m.state === 'experimental' ? 'no' : '' }, m.state)),
                        React.createElement("td", { className: "wrap" }, reason(k, m))))))),
            React.createElement("button", { disabled: !!busy, onClick: () => task('Measuring engines', async () => { const r = await api('acceleration', 'null'); if (r.status === 'passed') {
                    O(null);
                    I(r.id);
                } return r; }) }, "Measure engines"),
            React.createElement("p", null, "Three separate processes per engine. Takes a minute or more. Close other programs for steadier results.")),
        React.createElement("section", null,
            React.createElement("h2", null, h.gpu?.device || 'NVIDIA telemetry unavailable'),
            React.createElement("p", null, "Device 0 \u00B7 sampled every five seconds"),
            React.createElement("div", { className: "facts" }, Object.entries(h.gpu || { 'CUDA version of PyTorch': h.cuda, 'Apple MPS': h.mps, Providers: h.providers.join(', ') }).map(([k, v]) => React.createElement("div", { key: k },
                React.createElement("small", null, k),
                React.createElement("strong", null, String(v ?? 'Unavailable')))))),
        runs.length > 1 && React.createElement(React.Fragment, null,
            "Measurement ",
            React.createElement("select", { "aria-label": "Measurement", value: current, onChange: e => I(e.target.value) }, runs.map(r => React.createElement("option", { key: r.id, value: r.id },
                r.date.slice(0, 16).replace('T', ' '),
                " UTC \u00B7 ",
                r.hardware.gpu?.device || r.hardware.cpu)))),
        open && open.id === current ? React.createElement(Measured, { key: open.id, r: open }) : current && React.createElement("p", null, "Loading measurement\u2026"));
}
function App() {
    const [page, P] = S(0), [s, U] = S(null), [busy, B] = S(''), [err, F] = S(''), [model, M] = S('torch'), [file, H] = S(null), [out, O] = S(null), [batch, A] = S(1024), [keys, K] = S(['torch', 'tree', 'onnx', 'fused', 'int8']), [target, T] = S('fused'), [result, R] = S(null), [id, I] = S(''), [source, V] = S(''), [versions, W] = S([]);
    const refresh = () => api('status').then(U).catch(e => F(e.message));
    E(() => { refresh(); const t = setInterval(refresh, 5000); return () => clearInterval(t); }, []);
    E(() => { if (page === 3)
        api('registry').then(d => W(d.versions)).catch(e => F(e.message)); }, [page, result]);
    async function task(label, fn) {
        B(label);
        F('');
        try {
            const j = await fn();
            if (j?.status === 'failed')
                throw Error(j.error);
        }
        catch (e) {
            F(e.message);
        }
        finally {
            await refresh();
            B('');
        }
    }
    if (!s)
        return React.createElement("main", null, err || 'Connecting to lab…');
    const h = s.hardware, models = Object.keys(s.models), enabled = models.filter(k => s.models[k].available), validated = models.filter(k => s.models[k].state === 'validated'), history = s.history, runs = history.filter(r => r.kind === 'benchmark' && r.status === 'passed').sort((a, b) => b.date.localeCompare(a.date)), run = runs.find(r => r.id === id) || runs[0];
    const facts = (o) => React.createElement("div", { className: "facts" }, Object.entries(o).map(([k, v]) => React.createElement("div", { key: k },
        React.createElement("small", null, k),
        React.createElement("strong", null, String(v ?? 'Unavailable')))));
    return React.createElement(React.Fragment, null,
        React.createElement("aside", null,
            React.createElement("img", { src: "/deepvision.png", alt: "DeepVision Medical AI", style: { width: 138, display: "block", margin: "-35px auto 10px" } }),
            React.createElement("small", null, "BioVision Inference Lab"),
            React.createElement("nav", null, pages.map((p, i) => React.createElement("button", { key: p, className: page === i ? 'on' : '', onClick: () => P(i) }, p))),
            React.createElement("p", null,
                "Research use only",
                React.createElement("br", null),
                "No clinical validation")),
        React.createElement("main", null,
            React.createElement("header", null,
                React.createElement("small", null,
                    "LAB / ",
                    String(page + 1).padStart(2, '0')),
                React.createElement("span", null,
                    "\u25CF ",
                    busy || s.active || 'Idle')),
            React.createElement("h1", null, pages[page]),
            err && React.createElement("p", { role: "alert" }, err),
            page === 0 && React.createElement(React.Fragment, null,
                facts({ 'Validated engines': validated.length, 'Processor': h.cpu, 'GPU telemetry': h.gpu?.device || 'Unavailable', 'Benchmark runs': runs.length }),
                React.createElement("section", null,
                    React.createElement("small", null,
                        "LOCAL RUNTIME \u00B7 PYTORCH ",
                        h.torch),
                    React.createElement("h2", null, "Three-band oxygenation regression"),
                    React.createElement("p", null, validated.map(k => names[k]).join('  ·  ')),
                    React.createElement("button", { onClick: () => P(1) }, "Analyze spectra \u2192")),
                React.createElement(Chart, { run: runs[0] })),
            page === 1 && React.createElement("section", null,
                React.createElement("h2", null, "Reflectance input"),
                React.createElement("p", null, "Leave empty for a synthetic field. Upload headerless CSV triples [0,1] or RGB PNG/TIFF encoding 660, 730, 850 nm in that order. Ordinary photos are unsuitable. 4 MiB maximum."),
                React.createElement("input", { type: "file", accept: ".csv,.png,.tif,.tiff", onChange: e => { H(e.target.files[0]); O(null); } }),
                React.createElement("select", { value: model, onChange: e => M(e.target.value) }, validated.map(k => React.createElement("option", { key: k, value: k }, names[k]))),
                React.createElement("button", { disabled: !!busy, onClick: () => task('Analyzing', async () => { O(null); O(await api('infer/' + model + '?fmt=' + (!file ? 'sample' : /\.csv$/i.test(file.name) ? 'csv' : 'image'), file || '')); }) }, "Run inference"),
                out && React.createElement(React.Fragment, null,
                    React.createElement("h2", null,
                        out.source === 'sample' ? 'Synthetic field' : 'Uploaded spectra',
                        " \u00B7 ",
                        names[out.engine]),
                    React.createElement("p", null,
                        out.width,
                        " \u00D7 ",
                        out.height,
                        " \u00B7 Mean ",
                        out.mean.toFixed(4),
                        " \u00B7 ",
                        out.ms.toFixed(2),
                        " ms including load"),
                    React.createElement("div", { className: "maps" },
                        React.createElement(MapView, { data: out, input: true }),
                        React.createElement(MapView, { data: out, input: false }),
                        out.outside && React.createElement(MapView, { data: out, outside: true })),
                    React.createElement("p", null, out.training_range.known ? (100 * out.training_range.share).toFixed(1) + '% of the spectra are outside the range of ' + out.training_range.training + ', where about ' + Math.round(100 - 100 * out.training_range.quantile) + '% is expected. Predictions there are not supported by the training data. A spectrum inside the range can still be predicted wrongly.' : out.training_range.reason),
                    React.createElement("a", { download: "prediction.json", href: 'data:application/json,' + encodeURIComponent(JSON.stringify(out.map)) }, "\u2193 Predictions"),
                    " ",
                    React.createElement("a", { download: "prediction-with-provenance.json", href: 'data:application/json,' + encodeURIComponent(JSON.stringify({ map: out.map, raw: out.raw, width: out.width, height: out.height, out_of_range: out.out_of_range, training_range: out.training_range, outside: out.outside, engine: out.engine, provenance: out.provenance })) }, "\u2193 With provenance"))),
            page === 2 && React.createElement(Registry, { busy: busy, task: task, runs: history }),
            page === 3 && React.createElement("section", null,
                React.createElement("h2", null, "Convert neural checkpoint"),
                React.createElement("p", null, "Creates a candidate and validates it on 4,096 synthetic spectra. The active model does not change until you promote the candidate in the model registry."),
                React.createElement("select", { "aria-label": "Conversion", value: target, onChange: e => { T(e.target.value); V(''); R(null); } }, ['onnx', 'fused', 'int8'].map(k => React.createElement("option", { key: k, value: k },
                    names[k],
                    " \u00B7 ",
                    k === 'int8' ? 'static QDQ' : 'FP32'))),
                React.createElement("select", { "aria-label": "Source version", value: source, onChange: e => V(e.target.value) },
                    React.createElement("option", { value: "" },
                        "From active ",
                        target === 'onnx' ? 'PyTorch' : 'ONNX'),
                    versions.filter(v => v.model === (target === 'onnx' ? 'torch' : 'onnx')).map(v => React.createElement("option", { key: v.id, value: v.version },
                        "From ",
                        names[v.model],
                        " v",
                        v.version))),
                React.createElement("button", { disabled: !!busy, onClick: () => task('Converting', async () => { R(null); const r = await api('convert/' + target + (source && '?source=' + source), ''); R(r); return r; }) }, "Convert and validate"),
                result && React.createElement(React.Fragment, null,
                    React.createElement("h3", null,
                        result.status,
                        " \u00B7 ",
                        names[result.keys[0]],
                        " ",
                        result.provenance.outputs[0] ? 'v' + result.provenance.outputs[0].version : ''),
                    result.validation && facts(result.validation))),
            page === 4 && React.createElement(React.Fragment, null,
                React.createElement("section", null,
                    React.createElement("h2", null, "Benchmark settings"),
                    enabled.map(k => React.createElement("label", { key: k },
                        React.createElement("input", { type: "checkbox", checked: keys.includes(k), onChange: () => K(keys.includes(k) ? keys.filter(x => x !== k) : [...keys, k]) }),
                        names[k])),
                    React.createElement("p", null, "5 warm-ups \u00B7 50 measured repetitions \u00B7 synthetic spectra"),
                    React.createElement("select", { value: batch, onChange: e => A(+e.target.value) }, [1, 16, 64, 256, 1024, 4096].map(b => React.createElement("option", { key: b, value: b },
                        b,
                        " spectra"))),
                    React.createElement("button", { disabled: !keys.length || !!busy, onClick: () => task('Measuring', async () => { const r = await api('benchmark?batch=' + batch, JSON.stringify(keys)); if (r.status === 'passed')
                            I(r.id); return r; }) }, "Run benchmark")),
                "History ",
                React.createElement("select", { value: run?.id || '', onChange: e => I(e.target.value) }, runs.map(r => React.createElement("option", { value: r.id, key: r.id },
                    r.date.slice(0, 19),
                    " UTC \u00B7 batch ",
                    r.batch))),
                React.createElement(Chart, { run: run }),
                React.createElement(Tradeoff, { run: run })),
            page === 5 && React.createElement(Acceleration, { s: s, busy: busy, task: task, history: history }),
            page === 6 && React.createElement("section", null,
                React.createElement("h2", null, "Experiment archive"),
                React.createElement("p", null,
                    h.os,
                    " \u00B7 Python ",
                    h.python,
                    " \u00B7 ONNX Runtime ",
                    h.ort),
                React.createElement(Archive, { history: history, task: task })),
            page === 7 && React.createElement(Research, { busy: busy, task: task, history: history })));
}
ReactDOM.createRoot(document.getElementById('root')).render(React.createElement(App, null));
