const { test } = require("node:test");
const assert = require("node:assert/strict");
const { act, createFixture, propsOf } = require("./workspaceRc20.fixture.cjs");

const SCORE = "score_workspace_request", SUB = "subtitle_workspace";
const ok = (data = null) => ({ ok: true, busy: false, active_job_id: null, data });
const fail = error => ({ ok: false, busy: false, active_job_id: null, error });
const unknown = id => ({ ...fail("尚未确认配乐任务"), busy: true, active_job_id: id, status_unknown: true });
function snapshot(id, running, line, cursor) {
  return { ok: true, busy: running, active_job_id: running ? id : null, data: {
    job_id: id, state: running ? "running" : "completed", log_lines: [line], next_after: cursor, has_more: false
  } };
}
const change = fn => act(async () => { fn(); });
const dock = s => propsOf(s.editDock, p => p.onClick === s.app.startJob);
const subtitleStart = s => propsOf(s.dock, p => p.children?.includes?.("开始制作"));
const times = (s, ms) => [...s.timers.values()].filter(row => row.ms === ms).length;
const statusCalls = s => s.calls.filter(([key, action]) => key === SCORE && action === "status").map(row => row[2]);
const reply = (gate, value) => change(() => gate.resolve(value));
const dispatchTimer = (s, ms) => change(() => {
  const [token, timer] = [...s.timers].find(([,row]) => row.ms === ms);
  s.timers.delete(token);
  void timer.fn();
});
function fixture(t) {
  const s = createFixture();
  t.after(async () => { await s.dispose(); });
  s.api.start_job = s.api.resume_job = s.api.load_existing_task = async () => fail("仅记录调用");
  return s;
}

test("cold startup waits for the registry, then allows a single explicit click on idle", async t => {
  const s = fixture(t), first = Promise.withResolvers();
  s.api[SCORE] = () => first.promise;
  await s.mount();
  assert.equal(s.app.ready, true);
  assert.equal(s.app.activity.score, "checking");
  assert.equal(dock(s).disabled, true);
  await act(async () => { await s.app.startJob(); });
  await reply(first, ok());
  assert.equal(dock(s).disabled, false);
  assert.equal(s.count("start_job"), 0);
  assert.equal(s.count(SCORE, "context"), 0);
  assert.equal(s.count("save_preferences"), 0);
  await act(async () => { await dock(s).onClick(); });
  assert.equal(s.count("start_job"), 1);
});

test("unknown registration without an ID blocks every launch, shares one retry and does not replay actions", async t => {
  const s = fixture(t), retry = Promise.withResolvers();
  s.api[SCORE] = () => statusCalls(s).length === 1 ? unknown(null) : retry.promise;
  await s.mount();
  assert.equal(s.app.activity.score, "unknown");
  assert.equal(s.score.job, null);
  assert.equal(dock(s).disabled, true);
  assert.match(s.score.error, /尚未确认/);
  await act(async () => {
    await s.app.startJob();
    await s.app.resumeJob();
    await s.app.loadExistingTask();
  });
  await s.switch("score");
  assert.equal(s.score.canStart, false);
  await act(async () => { await s.score.start(); });
  await s.switch("subtitle-tail");
  assert.equal(subtitleStart(s).disabled, true);
  await act(async () => { await s.sub.changeJob("commit", {}); });
  await s.switch("new-job");
  await change(() => { void s.score.retryStatus(); void s.score.retryStatus(); });
  await dispatchTimer(s, 180);
  assert.deepEqual(statusCalls(s), [undefined, undefined]);
  assert.ok(s.score.checking);
  await reply(retry, ok());
  assert.equal(s.score.statusIssue, null);
  assert.equal(s.app.activity.blocked, false);
  assert.equal(dock(s).disabled, false);
  assert.equal(times(s, 750), 0);
  for (const method of ["start_job","resume_job","load_existing_task","probe_environment"]) assert.equal(s.count(method), 0);
  assert.equal(s.count(SCORE, "start") + s.count(SUB, "commit"), 0);
});

for (const initial of ["unknown", "bad snapshot"]) test(initial+" with known active ID rejoins actual polling and preserves log cursor", async t => {
  const s = fixture(t), id = "detected";
  const fault = initial === "unknown" ? unknown(id) : { ...fail("快照无法读取"), busy: true, active_job_id: id };
  const replies = [fault, snapshot(id,true,"一",12), snapshot(id,false,"二",30)];
  s.api[SCORE] = a => a === "status" ? replies.shift() : ok(s.overview);
  await s.mount();
  assert.equal(s.score.busy, true);
  assert.equal(s.score.statusIssue.jobId, id);
  assert.ok(dock(s).disabled);
  await s.fire(180);
  assert.equal(s.score.statusIssue, null);
  assert.equal(s.score.job.job_id, id);
  assert.equal(s.app.activity.score, "running");
  assert.equal(times(s,750), 1);
  await s.fire(750);
  assert.deepEqual(statusCalls(s), [undefined,{job_id:id,after:0},{job_id:id,after:12}]);
  assert.equal(s.app.activity.score,"idle");
  assert.deepEqual(s.score.logLines, ["一","二"]);
  assert.equal(times(s,750), 0);
  assert.equal(dock(s).disabled,false);
});

test("a bridge exception is retryable while a known idle service error does not block editing", async t => {
  const s = fixture(t);
  s.api[SCORE] = async () => { throw Error("连接暂时中断"); };
  await s.mount();
  assert.equal(dock(s).disabled,true);
  s.api[SCORE] = async () => ok();
  await act(async () => { await s.score.retryStatus(); });
  assert.equal(dock(s).disabled,false);
  assert.equal(s.score.error,"");
  s.api[SCORE] = async () => fail("未安装可选模块");
  await act(async () => { await s.score.retryStatus(); });
  assert.equal(dock(s).disabled,false);
  assert.match(s.score.error,/未安装/);
  assert.equal(times(s,180),0);
});

test("a failed historical lookup switches to the active worker without stale errors or duplicate polling", async t => {
  const s = fixture(t);
  const replies = [snapshot("old", true, "历史", 30), fail("找不到该配乐音效任务。"),
    snapshot("new",true,"当前",10), snapshot("new",false,"完成",20)];
  s.api[SCORE] = () => replies.shift();
  await s.mount();
  await s.fire(180);
  assert.equal(s.score.job.job_id,"new");
  assert.equal(s.score.error,"");
  assert.deepEqual(s.score.logLines,["当前"]);
  assert.equal(times(s,750),1);
  await s.fire(750);
  assert.deepEqual(statusCalls(s).at(-1),{job_id:"new",after:10});
  assert.deepEqual(s.score.logLines,["当前","完成"]);
  assert.equal(dock(s).disabled,false);
});

test("a rejected score start does not retry the write when the registry becomes idle", async t => {
  const s = fixture(t);
  s.api[SCORE] = a => a==="start" ? unknown(null) : a==="context" ? ok(s.overview) : ok();
  await s.mount();
  await s.switch("score");
  assert.ok(s.score.canStart);
  await act(async()=>{await s.score.start();});
  assert.equal(s.score.canStart,false);
  assert.equal(s.app.activity.score,"unknown");
  await s.fire(180);
  assert.ok(s.score.canStart);
  assert.equal(s.count(SCORE,"start"),1);
  assert.equal(s.count(SCORE,"context"),2);
});

for(const action of ["start_job","resume_job","load_existing_task"]) test(action+" holds a synchronous guard through delayed acknowledgement", async t => {
  const s=fixture(t), gate=Promise.withResolvers();
  s.api[action]=()=>gate.promise;
  await s.mount();
  const actions={start_job:dock(s).onClick,resume_job:s.app.resumeJob,load_existing_task:s.app.loadExistingTask};
  await change(()=>{void actions[action]();void actions[action]();});
  assert.equal(s.count(action),1);
  assert.equal(dock(s).disabled,true);
  await change(()=>{for(const fn of Object.values(actions))void fn();});
  assert.deepEqual(Object.keys(actions).map(key=>s.count(key)), Object.keys(actions).map(key=>key===action?1:0));
  assert.equal(s.count("probe_environment"),action==="start_job"?1:0);
  await reply(gate,fail("操作被拒绝"));
  assert.equal(s.count(action),1);
  assert.equal(dock(s).disabled,false);
  await act(async()=>{await actions[action]();});
  assert.equal(s.count(action),2);
});

for(const action of ["context","overview","timeline_details","parse_script"]) test("cross-view "+action+" keeps the desktop read lock until the actual reply", async t => {
  const s=fixture(t), hold=Promise.withResolvers();
  const key=action==="context"?SCORE:SUB;
  const original=s.api[key];
  s.api[key]=(a,p)=>a===action?hold.promise:original(a,p);
  if(action==="timeline_details"){
    s.overview.catalog_revision="initial";
    s.overview.timelines[0].details_loaded=false;
  }
  if(action==="parse_script")s.api.workspace_script_request=()=>({ok:true,path:"X:/mock/sample.txt",exists:true});
  await s.mount();
  await s.switch(key===SUB?"subtitle-tail":"score");
  if(action==="timeline_details")await dispatchTimer(s,150);
  assert.equal(s.count(key,action),1);
  await s.switch("new-job");
  assert.equal(s.app.activity.reads,1);
  assert.equal(dock(s).disabled,true);
  assert.match(s.app.activity.notice,/时间线/);
  await act(async()=>{await s.app.startJob();await s.app.resumeJob();});
  if(action==="context")await change(()=>hold.reject(Error("旧请求失败")));
  else await reply(hold,fail("旧请求取消"));
  assert.equal(s.app.activity.reads,0);
  assert.equal(dock(s).disabled,false);
  assert.equal(s.count("resume_job")+s.count("start_job"),0);
  await act(async()=>{await dock(s).onClick();});
  assert.equal(s.count("start_job"),1);
});

test("an older read keeps other module writes blocked even after the latest overview succeeds",async t=>{
  const s=fixture(t), earlier=Promise.withResolvers(), later=Promise.withResolvers();
  s.api[SCORE]=a=>a==="status"?ok():earlier.promise;
  const original=s.api[SUB];
  s.api[SUB]=(a,p)=>a==="overview"?later.promise:original(a,p);
  await s.mount();
  await s.switch("score");
  await s.switch("subtitle-tail");
  assert.equal(s.app.activity.reads,2);
  await reply(later,ok(s.overview));
  assert.equal(s.sub.catalogReady,true);
  assert.equal(subtitleStart(s).disabled,true);
  await act(async()=>{await s.sub.changeJob("retry",{});});
  await reply(earlier,ok(s.overview));
  assert.equal(s.app.activity.reads,0);
  assert.equal(subtitleStart(s).disabled,false);
  assert.equal(s.count(SUB,"retry"),0);
});

test("a hidden subtitle overview blocks the score start only, not the new selection",async t=>{
  const s=fixture(t), gate=Promise.withResolvers(), host=s.api[SUB];
  s.api[SUB]=(a,p)=>a==="overview"?gate.promise:host(a,p);
  s.api[SCORE]=a=>a==="context"?ok(s.overview):ok();
  await s.mount();
  await s.switch("subtitle-tail");
  await s.switch("score");
  assert.deepEqual(s.score.timelineIds,["tl"]);
  assert.equal(s.score.canStart,false);
  await act(async()=>{await s.score.start();});
  await reply(gate,ok(s.overview));
  assert.ok(s.score.canStart);
  assert.equal(s.count(SCORE,"start"),0);
});

test("an unreadable registry cannot lose an established job or its log cursor", async t => {
  const s = fixture(t);
  const replies = [snapshot("known", true, "开始", 15), unknown(null), snapshot("known", false, "完成", 25)];
  s.api[SCORE] = () => replies.shift();
  await s.mount();
  await s.fire(180);
  assert.equal(s.app.activity.score, "unknown");
  assert.equal(s.score.statusIssue.jobId, "known");
  assert.deepEqual(s.score.logLines, ["开始"]);
  await s.fire(750);
  assert.deepEqual(statusCalls(s).at(-1), { job_id: "known", after: 15 });
  assert.deepEqual(s.score.logLines, ["开始", "完成"]);
  assert.equal(s.score.busy, false);
  assert.equal(s.score.error, "");
});

test("an unavailable historical job and a failed registry check are both visible until recovery", async t => {
  const s = fixture(t);
  const replies = [snapshot("old", true, "开始", 15), fail("无法读取历史任务"), fail("暂时无法连接"),
    ok(), ok()];
  s.api[SCORE] = () => replies.shift();
  await s.mount();
  await s.fire(180);
  assert.match(s.score.error, /无法读取历史任务/);
  assert.match(s.score.error, /暂时无法连接/);
  assert.equal(dock(s).disabled, true);
  await s.fire(750);
  assert.deepEqual(statusCalls(s).slice(-2), [{ job_id: "old", after: 15 }, undefined]);
  assert.equal(dock(s).disabled, false);
  assert.match(s.score.error, /未找到上次配乐音效任务/);
  assert.doesNotMatch(s.score.error, /暂时无法连接/);
});

test("removal of a completed task log leaves the confirmed result and allows editing", async t => {
  const s = fixture(t);
  const completed = snapshot("done", false, "已保存", 10);
  completed.data.has_more = true;
  const replies = [completed, fail("历史日志已移除"), ok()];
  s.api[SCORE] = () => replies.shift();
  await s.mount();
  assert.equal(dock(s).disabled, false);
  await s.fire(180);
  assert.equal(s.score.job.state, "completed");
  assert.deepEqual(s.score.logLines, ["已保存"]);
  assert.match(s.score.error, /历史日志已移除/);
  assert.equal(dock(s).disabled, false);
  assert.equal(times(s, 750) + times(s, 40), 0);
});

test("a discarded context can still signal a live worker while the launch page is visible", async t => {
  const s = fixture(t), gate = Promise.withResolvers();
  s.api[SCORE] = action => action === "context" ? gate.promise : ok();
  await s.mount();
  await s.switch("score");
  await s.switch("new-job");
  await reply(gate, unknown(null));
  assert.equal(s.app.activity.reads, 0);
  assert.equal(s.app.activity.score, "unknown");
  assert.equal(dock(s).disabled, true);
  await s.fire(180);
  assert.equal(dock(s).disabled, false);
  assert.equal(s.count("start_job"), 0);
});

test("a subtitle start timeout stays guarded across views until the actual recent query settles", async t => {
  const s = fixture(t), gate = Promise.withResolvers();
  await s.mount();
  await s.switch("subtitle-tail");
  const host = s.api[SUB];
  s.api[SUB] = (action, payload) => action === "start" ? fail("提交结果超时")
    : action === "recent" ? gate.promise : host(action, payload);
  await act(async () => { await s.sub.changeJob("start", {}); });
  await s.switch("new-job");
  assert.equal(s.app.activity.subtitle, "checking");
  assert.equal(dock(s).disabled, true);
  assert.match(s.app.activity.notice, /核对字幕尾帧/);
  await act(async () => { await s.app.startJob(); });
  await reply(gate, ok({ jobs: [] }));
  assert.equal(dock(s).disabled, false);
  assert.equal(s.count("start_job"), 0);
  assert.equal(s.count(SUB, "start"), 1);
  assert.equal(s.count(SUB, "recent"), 2);
  assert.match(s.sub.error, /提交结果超时/);
});

for (const page of ["score", "subtitle-tail"]) test(page+" acknowledgement protects other writes before the next render", async t => {
  const s = fixture(t);
  s.api[SCORE] = action => action === "context" ? ok(s.overview) : action === "start"
    ? snapshot("accepted", true, "开始", 15) : ok();
  const host = s.api[SUB];
  s.api[SUB] = (action, payload) => action === "start"
    ? { ok: true, busy: true, data: { job_id: "accepted", status: "running", episodes: [] } }
    : host(action, payload);
  await s.mount();
  await s.switch(page);
  await act(async () => {
    if (page === "score") await s.score.start();
    else await s.sub.changeJob("start", {});
    await s.app.startJob();
  });
  assert.equal(s.count(SCORE, "start") + s.count(SUB, "start"), 1);
  assert.equal(s.count("start_job"), 0);
});

test("a lost score start response checks the real worker without repeating start", async t => {
  const s = fixture(t);
  s.api[SCORE] = action => {
    if (action === "context") return ok(s.overview);
    if (action === "start") throw Error("响应丢失");
    return statusCalls(s).length === 1 ? ok() : snapshot("accepted", true, "开始", 15);
  };
  await s.mount();
  await s.switch("score");
  await act(async () => { await s.score.start(); });
  assert.equal(s.app.activity.score, "unknown");
  await s.switch("new-job");
  assert.equal(dock(s).disabled, true);
  await s.fire(180);
  assert.equal(s.app.activity.score, "running");
  assert.equal(s.score.job.job_id, "accepted");
  assert.equal(s.count(SCORE, "start"), 1);
  assert.equal(s.score.error, "");
});

test("a lost start followed by confirmed idle leaves a manual retry and no phantom job", async t => {
  const s = fixture(t);
  s.api[SCORE] = action => {
    if (action === "context") return ok(s.overview);
    if (action === "start") throw Error("响应丢失");
    return ok();
  };
  await s.mount();
  await s.switch("score");
  await act(async () => { await s.score.start(); });
  await s.fire(180);
  assert.equal(s.score.job, null);
  assert.equal(s.score.canStart, true);
  assert.match(s.score.error, /手动重试/);
  assert.equal(s.count(SCORE, "start"), 1);
  assert.equal(times(s, 750), 0);
});
