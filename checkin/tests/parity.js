// Runs the simulator's own code with supplied random draws. Usage: node parity.js index.html < input.json
const fs = require('fs');
const code = fs.readFileSync(process.argv[2], 'utf8').match(/<script>\n([\s\S]*?)<\/script>/)[1];
const inp = JSON.parse(fs.readFileSync(0, 'utf8'));
let i = 0;
const api = new Function(code.replace('function randn()', 'function _unused()') +
  '\nreturn {buildSchedule,buildPvObligations,runSim,set:(f)=>{randn=f}};var randn;')();
api.set(() => inp.normals[i++]);
const out = {};
for (const s of ['funding_ratio', 'constant_mix', 'bucket']) {
  i = 0;
  const schedule = api.buildSchedule(497500, 300, 2026, 4, 0.02, 2027, 7, 0.04);
  const r = api.runSim({schedule, pvObl: api.buildPvObligations(schedule, 0.03 / 12), windfall: 500000,
    initInvFrac: 0.7, strategy: s, savingsRate: 0.03, invMean: 0.06, invVol: 0.15, nSims: inp.n,
    fundingTarget: 1.3, fundingBand: 0.2, mixTarget: 0.67, bucketMonths: 12,
    contribAmount: 100, contribTarget: 'investments', contribInterval: 1});
  out[s] = {ins: r.insolvencyRate, p50: r.pcts.p50, p10: r.pcts.p10, pay: schedule.map(x => x.payment)};
}
console.log(JSON.stringify(out));
