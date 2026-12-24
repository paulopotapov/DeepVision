const { useState: S, useEffect: E } = React;
const names = { torch: 'PyTorch FP32', tree: 'XGBoost', onnx: 'ONNX FP32', fused: 'ONNX fused', int8: 'ONNX INT8', cuda: 'CUDA FP32', half: 'CUDA FP16', ort_gpu: 'ONNX CUDA', trt: 'TensorRT EP' };
const pages = ['Overview', 'Image analysis', 'Model registry', 'Optimization lab', 'Benchmarks', 'GPU monitor', 'Reports'];
async function api(url, body) {
    const r = await fetch('/api/' + url, body === undefined ? {} : { method: 'POST', body, headers: typeof body === 'string' ? { 'Content-Type': 'application/json' } : {} });
    const j = await r.json();
    if (!r.ok)
        throw Error(JSON.stringify(j.detail));
    return j;
}
function MapView({ data, input }) {
    const ref = React.useRef(null);
    E(() => {
        const c = ref.current, ctx = c.getContext('2d'), im = ctx.createImageData(c.width, c.height);
        data.map.forEach((v, i) => {
            const rgb = input ? data.input.slice(i * 3, i * 3 + 3) : [20 + 220 * v ** 3, 32 + 220 * v, 85 + 95 * Math.sin(5 * v)];
            im.data.set([...rgb, 255], 4 * i);
        });
        ctx.putImageData(im, 0, 0);
    }, [data]);
    return React.createElement("div", null,
        React.createElement("h3", null, input ? 'Band composite' : 'Predicted fraction'),
        React.createElement("canvas", { width: data.width, height: data.height, ref: ref }),
        input ? '660 / 730 / 850 nm · scaled to input maximum' : React.createElement("div", { className: "scale" },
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
            React.createElement("p", null, "Synthetic training data. GPU paths unvalidated. A version can be promoted after it passes validation. ONNX variants must be validated against the PyTorch version of the same release, so promote them together when PyTorch changes."),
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
                " spectra \u00B7 seed ",
                x.detail.seed,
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
                [['Models used', open.provenance.models], ['Models created', open.provenance.outputs], ['Data', open.provenance.datasets]].filter(([, l]) => l.length).map(([t, l]) => React.createElement(React.Fragment, { key: t },
                    React.createElement("dt", null, t),
                    React.createElement("dd", null, l.map(x => React.createElement("div", { key: (x.model || x.name) + x.version },
                        x.model || x.name,
                        " v",
                        x.version,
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
    const h = s.hardware, models = Object.keys(s.models), enabled = models.filter(k => s.models[k].available), history = s.history, runs = history.filter(r => r.kind === 'benchmark' && r.status === 'passed').sort((a, b) => b.date.localeCompare(a.date)), run = runs.find(r => r.id === id) || runs[0];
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
                facts({ 'Available engines': enabled.length, 'Processor': h.cpu, 'GPU telemetry': h.gpu?.device || 'Unavailable', 'Benchmark runs': runs.length }),
                React.createElement("section", null,
                    React.createElement("small", null,
                        "LOCAL RUNTIME \u00B7 PYTORCH ",
                        h.torch),
                    React.createElement("h2", null, "Three-band oxygenation regression"),
                    React.createElement("p", null, enabled.map(k => names[k]).join('  ·  ')),
                    React.createElement("button", { onClick: () => P(1) }, "Analyze spectra \u2192")),
                React.createElement(Chart, { run: runs[0] })),
            page === 1 && React.createElement("section", null,
                React.createElement("h2", null, "Reflectance input"),
                React.createElement("p", null, "Leave empty for a synthetic field. Upload headerless CSV triples [0,1] or RGB PNG/TIFF encoding 660, 730, 850 nm in that order. Ordinary photos are unsuitable. 4 MiB maximum."),
                React.createElement("input", { type: "file", accept: ".csv,.png,.tif,.tiff", onChange: e => { H(e.target.files[0]); O(null); } }),
                React.createElement("select", { value: model, onChange: e => M(e.target.value) }, enabled.map(k => React.createElement("option", { key: k, value: k }, names[k]))),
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
                        React.createElement(MapView, { data: out, input: false })),
                    React.createElement("a", { download: "prediction.json", href: 'data:application/json,' + encodeURIComponent(JSON.stringify(out.map)) }, "\u2193 Predictions"),
                    " ",
                    React.createElement("a", { download: "prediction-with-provenance.json", href: 'data:application/json,' + encodeURIComponent(JSON.stringify({ map: out.map, raw: out.raw, width: out.width, height: out.height, out_of_range: out.out_of_range, engine: out.engine, provenance: out.provenance })) }, "\u2193 With provenance"))),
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
            page === 5 && React.createElement("section", null,
                React.createElement("h2", null, h.gpu?.device || 'NVIDIA telemetry unavailable'),
                React.createElement("p", null, "Device 0 \u00B7 sampled every five seconds \u00B7 GPU engines unvalidated"),
                facts(h.gpu || { CUDA: h.cuda, Providers: h.providers }),
                React.createElement("p", null,
                    "Lab job \u00B7 ",
                    s.active || busy || 'Idle')),
            page === 6 && React.createElement("section", null,
                React.createElement("h2", null, "Experiment archive"),
                React.createElement("p", null,
                    h.os,
                    " \u00B7 Python ",
                    h.python,
                    " \u00B7 ONNX Runtime ",
                    h.ort),
                React.createElement(Archive, { history: history, task: task }))));
}
ReactDOM.createRoot(document.getElementById('root')).render(React.createElement(App, null));
