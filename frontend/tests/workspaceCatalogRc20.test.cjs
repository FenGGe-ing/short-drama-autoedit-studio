const { test } = require("node:test");
const assert = require("node:assert/strict");
const {createFixture, propsOf, act} = require("./workspaceRc20.fixture.cjs");

const SUB = "subtitle_workspace", SCORE = "score_workspace_request";
const ok = (data,busy=false) => ({ok:true,busy,data,active_job_id:null});
const fail = error => ({ok:false,busy:false,error,active_job_id:null});
const control = (s, label) => propsOf(s.view,p => p.label===label || p["aria-label"]===label);
const start = s => propsOf(s.dock,p=>Array.isArray(p.children) && (p.children.includes("开始制作") || p.children.includes("制作中…")));
const click = props => act(async()=>{assert.ok(!props.disabled); await props.onClick();});
const calls = (s,action) => s.calls.filter(c=>c[1]===action).map(c=>c[2]);
const change = fn=>act(async()=>{fn();});
const select = (s,ids)=>change(()=>s.sub.setTimelines(ids));
const mode = (s,value)=>change(()=>control(s,"制作内容").onChange(value));
const track = (s,value)=>change(()=>control(s,"对白音轨").onValueChange(value));
const entry = (id,name="同名")=>({id,name,kit_output:false,fps:null,audio_tracks:[],details_loaded:false,episode:null});
function detail(data,request,tracks=[1,2]){
  return ok({project_id:data.project_id,catalog_revision:data.catalog_revision,timelines:
    data.timelines.filter(row=>request.timelines.includes(row.id)).map(row=>({...row,fps:25,details_loaded:true,
      audio_tracks:tracks.map(index=>({index,enabled:true,clip_count:2,name:"轨"+index}))}))});
}
async function setup(t,page="subtitle-tail"){
  const s=createFixture();
  t.after(async()=>{await s.dispose();});
  Object.assign(s.overview,{catalog_revision:"r1",current_timeline:"a",timelines:[entry("a"),entry("b"),entry("c","丙")]});
  s.subJob={job_id:"sub",status:"completed",kind:"pipeline",episodes:[]};
  s.scoreJob={job_id:"score",state:"completed",log_lines:[],next_after:0};
  s.api[SUB]=async(action,p)=>{
    if(action==="recent")return ok({jobs:[]});
    if(action==="overview")return ok(structuredClone(s.overview));
    if(action==="timeline_details")return detail(s.overview,p);
    if(action==="start")return ok(s.subJob);
    if(action==="poll")return ok({job:s.subJob,events:[]});
    throw new Error("unexpected subtitle "+action);
  };
  s.api[SCORE]=async(action,p)=>{
    if(action==="status")return ok(p?.job_id ? s.scoreJob : null);
    if(action==="context")return ok(structuredClone(s.overview));
    if(action==="start")return ok(s.scoreJob);
    throw new Error("unexpected score "+action);
  };
  await s.mount();
  await s.switch(page);
  return s;
}

test("automatic entry is light, debounced batches contain only selected missing rows and same-revision cache survives navigation",async t=>{
  const s=await setup(t);
  assert.deepEqual(calls(s,"overview"),[{refresh:false}]);
  assert.equal(s.count(SUB,"timeline_details"),0);
  await select(s,["a","b","c"]);
  await select(s,["a","b"]);
  await s.fire(150);
  assert.deepEqual(calls(s,"timeline_details"),[{project_id:"stable",catalog_revision:"r1",timelines:["a","b"]}]);
  assert.deepEqual(s.sub.availableTracks.map(a=>a.index),[1,2]);
  await track(s,"2");
  await select(s,["b","c"]);
  assert.equal(start(s).disabled,true);
  await s.fire(150);
  assert.deepEqual(calls(s,"timeline_details")[1].timelines,["c"]);
  await s.switch("score");
  assert.deepEqual(calls(s,"context")[0],{installation:"component",resolve_home:"",refresh:false});
  await s.switch("subtitle-tail");
  assert.deepEqual(s.sub.timelines,["b","c"]);
  assert.equal(s.sub.form.track,"2");
  assert.equal(start(s).disabled,false);
  assert.equal(s.count(SUB,"timeline_details"),2);
  assert.equal(s.sub.detailsPending,false);
  assert.deepEqual(calls(s,"overview").map(x=>x.refresh),[false,false]);
  await click(start(s));
  assert.equal(calls(s,"start")[0].catalog_revision,"r1");
  assert.deepEqual(calls(s,"start")[0].timeline_names,{b:"同名",c:"丙"});
  assert.equal(calls(s,"start")[0].dialogue_track,2);
  assert.equal(calls(s,"overview").at(-1).refresh,false);
});

test("empty selection, pure endframe and an inactive tab issue no track reads",async t=>{
  const s=await setup(t);
  await select(s,[]);
  assert.ok(![...s.timers.values()].some(timer=>timer.ms===150));
  await click(control(s,"刷新时间线"));
  assert.deepEqual(s.sub.timelines,[]);
  await mode(s,"endframe");
  await select(s,["b"]);
  await s.switch("score");
  await s.switch("subtitle-tail");
  assert.equal(s.count(SUB,"timeline_details"),0);
  assert.ok(![...s.timers.values()].some(timer=>timer.ms===150));
  await click(start(s));
  assert.equal(calls(s,"start")[0].kind,"endframe");
  assert.equal(calls(s,"start")[0].dialogue_track,0);
  assert.deepEqual(calls(s,"overview").map(p=>p.refresh),[false,true,false,false]);
});

test("manual track survives revision changes, failed reads and retry, but cannot submit invalid tracks",async t=>{
  const s=await setup(t);
  await s.fire(150);
  await track(s,"2");
  const sub=s.api[SUB];
  s.api[SUB]=async(a,p)=>a==="timeline_details"?fail("轨道读取失败"):sub(a,p);
  s.overview.catalog_revision="r2";
  await click(control(s,"刷新时间线"));
  assert.equal(start(s).disabled,true);
  await s.fire(150);
  assert.match(s.sub.detailsError,/轨道读取失败/);
  assert.equal(control(s,"对白音轨").value,"2");
  assert.equal(start(s).disabled,true);
  s.api[SUB]=async(a,p)=>a==="timeline_details"?detail(s.overview,p,[1]):sub(a,p);
  await click(propsOf(s.view,p=>p.children==="重试读取音轨"));
  await s.fire(150);
  assert.equal(s.sub.detailsError,"");
  assert.equal(s.sub.manualUnavailable,true);
  assert.equal(start(s).disabled,true);
  await mode(s,"endframe");
  assert.equal(start(s).disabled,false);
  await mode(s,"subtitles");
  assert.equal(start(s).disabled,true);
  await track(s,"0");
  assert.equal(start(s).disabled,false);
});

for (const mismatch of ["project_id","catalog_revision","id","name","details_loaded","missing","duplicate"]) {
  test("reject mismatched detail "+mismatch+" while keeping auto available",async t=>{
    const s=await setup(t);
    const sub=s.api[SUB];
    s.api[SUB]=async(a,p)=>{
      if(a!=="timeline_details")return sub(a,p);
      const res=detail(s.overview,p);
      if(mismatch==="missing")res.data.timelines=[];
      else if(mismatch==="duplicate")res.data.timelines.push(res.data.timelines[0]);
      else if(mismatch in res.data)res.data[mismatch]="stale";
      else res.data.timelines[0][mismatch]=mismatch==="details_loaded"?false:"stale";
      return res;
    };
    await s.fire(150);
    assert.ok(s.sub.detailsError);
    assert.deepEqual(s.sub.availableTracks,[]);
    assert.equal(start(s).disabled,false);
  });
}

test("a superseded track response never modifies newer rows or becomes cached",async t=>{
  const s=await setup(t);
  const sub=s.api[SUB], old=Promise.withResolvers();
  s.api[SUB]=(a,p)=>a==="timeline_details"&&p.timelines[0]==="a"?old.promise:sub(a,p);
  // Invoke the timer without awaiting its pending backend response.
  const [id,timer]=[...s.timers].find(([,v])=>v.ms===150);
  s.timers.delete(id);
  await change(()=>void timer.fn());
  assert.equal(start(s).disabled,true);
  await select(s,["b"]);
  await s.fire(150);
  await change(()=>old.resolve(detail(s.overview,{timelines:["a"]},[8])));
  assert.deepEqual(s.sub.availableTracks.map(t=>t.index),[1,2]);
  assert.equal(s.sub.overview.timelines[0].details_loaded,false);
  await select(s,["a"]);
  assert.ok(s.sub.detailsPending);
});

for(const page of ["score","subtitle-tail"])test(page+" stale context, failure, empty selection, deletion, duplicate IDs and changed project",async t=>{
  const s=await setup(t,page), isScore=page==="score";
  const key=isScore?SCORE:SUB, action=isScore?"context":"overview";
  const state=()=>isScore?s.score:s.sub;
  const selected=()=>isScore?s.score.timelineIds:s.sub.timelines;
  const choose=ids=>change(()=>isScore?s.score.setTimelineIds(ids):s.sub.setTimelines(ids));
  const allowed=()=>isScore?s.score.canStart:!start(s).disabled;
  const refresh=()=>act(async()=>{await state().refresh();});
  const host=s.api[key], old=Promise.withResolvers();
  await choose(["b"]);
  await s.switch("assets");
  s.api[key]=(a,p)=>a===action?old.promise:host(a,p);
  await s.switch(page);
  assert.deepEqual(selected(),["b"]);
  assert.equal(state().overview.timelines.length,3);
  assert.equal(allowed(),false);
  await s.switch("assets");
  s.api[key]=(a,p)=>a===action?fail("未连接"):host(a,p);
  await s.switch(page);
  assert.deepEqual(selected(),["b"]);
  assert.equal(allowed(),false);
  assert.match(state().error,/未连接/);
  s.api[key]=host;
  s.overview.current_timeline="c";
  await refresh();
  assert.deepEqual(selected(),["b"]);
  assert.equal(calls(s,action).at(-1).refresh,true);
  await change(()=>old.resolve(ok({...s.overview,project_id:"stale"})));
  assert.equal(state().overview.project_id,"stable");
  assert.equal(allowed(),true);
  await choose([]);
  await refresh();
  assert.deepEqual(selected(),[]);
  await choose(["b"]);
  s.overview.timelines=[entry("a"),entry("c")];
  await refresh();
  assert.deepEqual(selected(),[]);
  assert.equal(allowed(),false);
  s.overview.timelines=[entry("a"),entry("a")];
  await refresh();
  assert.match(state().error,/重复/);
  assert.equal(allowed(),false);
  s.overview={...s.overview,project_id:"other",current_timeline:"c",timelines:[entry("b"),entry("c")]};
  await refresh();
  assert.deepEqual(selected(),["c"]);
});

test("manual script assignment requires an explicit replacement after an episode vanishes",async t=>{
  const s=await setup(t);
  let episodes=[{key:"1",title:"甲"},{key:"2",title:"乙"}];
  const sub=s.api[SUB];
  s.api.workspace_script_request=async()=>({ok:true,path:"X:/mock/book.txt",exists:true});
  s.api[SUB]=(action,p)=>action==="parse_script"?ok({id:"script",episodes,mapping:{a:"1"}}):sub(action,p);
  await click(control(s,"刷新时间线"));
  assert.deepEqual(calls(s,"parse_script")[0],{path:"X:/mock/book.txt",project_id:"stable",catalog_revision:"r1"});
  await change(()=>control(s,"同名 ID a的剧本集数").onChange({currentTarget:{value:"2"}}));
  await click(control(s,"刷新时间线"));
  assert.equal(s.sub.form.mapping.a,"2");
  episodes=episodes.slice(0,1);
  await act(async()=>{await s.sub.scriptBinding.retry();});
  assert.equal(s.sub.form.mapping.a,"");
  assert.equal(start(s).disabled,true);
  await change(()=>control(s,"同名 ID a的剧本集数").onChange({currentTarget:{value:"__transcribe"}}));
  assert.equal(start(s).disabled,false);
});

for(const page of ["score","subtitle-tail"])test(page+" generated copies appear on a light reread, keeping original selection",async t=>{
  const s=await setup(t,page), isScore=page==="score";
  const key=isScore?SCORE:SUB, action=isScore?"context":"overview",host=s.api[key];
  s.api[key]=(a,p)=>a==="start"?ok(isScore?{...s.scoreJob,state:"running"}:{...s.subJob,status:"running"},true):host(a,p);
  if(isScore)await act(async()=>{await s.score.start();});
  else await click(start(s));
  assert.equal(s.count(key,"start"),1);
  assert.deepEqual(calls(s,"start")[0].timeline_names,{a:"同名"});
  s.overview.timelines.push({...entry("copy"),kit_output:true});
  s.overview.current_timeline="copy";
  s.overview.catalog_revision="r2";
  await s.fire(isScore?180:300);
  assert.deepEqual(calls(s,action).map(p=>p.refresh),[false,false]);
  const state=isScore?s.score:s.sub;
  assert.equal(state.overview.timelines.length,4);
  assert.deepEqual(isScore?state.timelineIds:state.timelines,["a"]);
});

test("a deleted score job releases polling only after a separate idle discovery",async t=>{
  const s=await setup(t,"score"), host=s.api[SCORE];
  s.api[SCORE]=(a,p)=>a==="start"?ok({...s.scoreJob,state:"running"},true):
    a==="status"&&p?.job_id?fail("找不到该配乐音效任务。"):host(a,p);
  await act(async()=>{await s.score.start();});
  await s.fire(180);
  assert.equal(s.score.busy,false);
  assert.match(s.score.error,/找不到/);
  assert.ok(s.score.catalogReady);
});

test("a failed status read or failed idle discovery cannot unlock scoring",async t=>{
  const s=await setup(t,"score");
  let status="missing";
  s.api[SCORE]=(a,p)=>{
    if(a==="start")return ok({...s.scoreJob,state:"running"},true);
    if(a==="status"&&p?.job_id&&status==="missing")return fail("找不到该配乐音效任务。");
    if(a==="status"&&status==="missing")return fail("无法连接");
    if(a==="status")return ok(s.scoreJob);
    return ok(s.overview);
  };
  await act(async()=>{await s.score.start();});
  await s.fire(180);
  assert.equal(s.score.busy,true);
  assert.equal(s.score.canStart,false);
  assert.match(s.score.error,/无法连接/);
  status="restored";
  await s.fire(750);
  assert.equal(s.score.busy,false);
  assert.equal(s.score.error,"");
});

test("a lost Start reply triggers discovery without resubmission",async t=>{
  const s=await setup(t);
  const host=s.api[SUB];
  const next={...s.subJob,status:"running"};
  s.api[SUB]=(a,p)=>{
    if(a==="start")return fail("达芬奇或字幕尾帧组件响应超时，请刷新任务状态。");
    if(a==="recent")return ok({jobs:[next]},true);
    if(a==="poll")return ok({job:next,events:[]},true);
    return host(a,p);
  };
  await click(start(s));
  assert.equal(s.count(SUB,"start"),1);
  assert.equal(s.sub.job.job_id,next.job_id);
  assert.equal(s.sub.busy,true);
  assert.equal(s.sub.error,"");
  assert.equal(start(s).disabled,true);
});

test("failed script recheck preserves the visible choice and retries with get only",async t=>{
  const s=await setup(t);
  const host=s.api[SUB];
  let online=true;
  s.api.workspace_script_request=async()=>online?{ok:true,path:"X:/mock/book.txt",exists:true}:fail("暂时不可用");
  s.api[SUB]=(a,p)=>a==="parse_script"?ok({id:"script",episodes:[{key:"1",title:"甲"}],mapping:{a:"1"}}):host(a,p);
  await click(control(s,"刷新时间线"));
  await change(()=>control(s,"同名 ID a的剧本集数").onChange({currentTarget:{value:"__transcribe"}}));
  await s.switch("assets");
  online=false;
  await s.switch("subtitle-tail");
  assert.equal(s.sub.form.scriptPath,"X:/mock/book.txt");
  assert.equal(s.sub.form.mapping.a,"__transcribe");
  assert.equal(start(s).disabled,true);
  online=true;
  await act(async()=>{await s.sub.scriptBinding.retry();});
  assert.equal(s.sub.form.mapping.a,"__transcribe");
  assert.equal(start(s).disabled,false);
  assert.equal(s.count("workspace_script_request","set"),0);
});

test("a project change during model verification cannot post the old scoring selection",async t=>{
  const s=await setup(t,"score"), gate=Promise.withResolvers();
  s.api.probe_environment=()=>gate.promise;
  let submitted;
  await change(()=>{submitted=s.score.start();});
  await s.switch("assets");
  s.overview.project_id="new";
  await s.switch("score");
  await act(async()=>{gate.resolve(s.initial.environment);await submitted;});
  assert.equal(s.score.overview.project_id,"new");
  assert.equal(s.count(SCORE,"start"),0);
});

test("a lightweight row without a revision cannot fall back to an unchecked submission",async t=>{
  const s=await setup(t);
  delete s.overview.catalog_revision;
  await click(control(s,"刷新时间线"));
  assert.equal(s.sub.catalogReady,false);
  assert.equal(start(s).disabled,true);
});
