const { test } = require("node:test");
const assert = require("node:assert/strict");
const {createFixture, propsOf, act} = require("./workspaceRc20.fixture.cjs");
const run = (id, name, probe) => test(id+" "+name, async t => {
  const s = createFixture();
  t.after(async () => { await s.dispose(); });
  await probe(s);
});
const ok = (data, busy=false) => ({ok:true, busy, data});
const subtitle = "subtitle_workspace";
const score = "score_workspace_request";
const click = props => act(async () => {assert.equal(!!props.disabled,false);await props.onClick();});
const actionOf = (s,text) => propsOf(s.dock,p => Array.isArray(p.children) && p.children.includes(text));


for (const mode of ["late","empty","webview"]) run("B1-"+mode,"a late native bridge takes over all calls and settings", async s => {
  if (mode==="webview") window.chrome = { webview: {} };
  await s.mount(mode);
  assert.equal(s.app.ready,false);
  await s.fire(2500);
  // Only an ordinary browser can enter standalone preview.
  assert.equal(s.app.ready,mode==="late");
  await act(async()=>{s.connect();});
  assert.equal(s.lib.isDesktopHost(),true);
  assert.equal(s.app.ready,true);
  assert.equal(s.app.bootError,"");
  assert.equal(s.count("get_initial_state"),1);
  await s.lib.bridge.workspace_script_request("get",{scope:"score",project_id:"test"});
  assert.equal(s.count("workspace_script_request"),1);
  await act(async()=>{await s.app.requestCloseWindow()});
  assert.equal(s.closed[0].script,s.saved.script);
  assert.equal(s.closed[0].title,s.saved.title);
});

for (const mode of ["reject","malformed"]) run("B2-"+mode,"bootstrap failure blocks writes until settings are recovered", async s=>{
  s.api.get_initial_state=async()=> {
    if(mode==="reject")throw new Error("simulated initial read failure");
    return {runtime:s.initial.runtime};
  };
  await s.mount();
  assert.ok(s.app.bootError);
  assert.equal(s.app.ready,false);
  await act(async()=>{s.app.setField("title","修改剧名");await s.app.startJob();await s.app.requestCloseWindow();});
  assert.equal(s.count("start_job"),0);
  assert.deepEqual(s.closed,[{title:"修改剧名"}]);
  assert.equal(s.writes.length,0);
  s.api.get_initial_state=async()=>s.initial;
  await act(async()=>{s.app.retryBoot();});
  assert.equal(s.app.ready,true);
  assert.equal(s.writes.length,1);
  assert.equal(s.writes[0].title,"修改剧名");
  assert.equal(s.writes[0].script,s.saved.script);
  assert.equal(s.writes[0].plan_only,true);
});
run("B2-control","a successful late preference read retains unrelated values",async s=>{
  const boot=Promise.withResolvers();
  s.api.get_initial_state=()=>boot.promise;
  await s.mount();
  await act(async()=>{s.app.setField("title","修改剧名");});
  await act(async()=>{boot.resolve(s.initial)});
  assert.equal(s.writes[0].script,s.saved.script);
  assert.equal(s.writes[0].plan_only,true);

});

run("V1","nested output validation targets output",async s=>{
  s.api.start_job=async()=>({ok:false,error:"请选择分集素材目录之外的位置保存任务。"});
  await s.mount();
  await act(async()=>{s.app.setField("output_root","input/new");});
  await act(async()=>{await s.app.startJob()});
  assert.equal(s.count("start_job"),1);
  assert.equal(s.app.validationSignal.field,"output_root");

});

const originalSubtitle = async (s, send) => {
  s.api.workspace_script_request=async()=>({ok:true,path:"X:/mock/fixture.txt",exists:true});
  s.api[subtitle]=async(action,payload)=>{
    if(action==="recent") return ok({jobs:[]});
    if(action==="overview") return ok(structuredClone(s.overview));
    if(action==="parse_script")return ok({id:"parsed-"+s.count(subtitle,"parse_script"),filename:"fixture.txt",
      mapping:{tl:"1"},episodes:[{key:"1",title:"甲"},{key:"2",title:"乙"}]});
    if(action==="start"){send.push(payload);return ok({job_id:"fixture",status:"completed",kind:"subtitles",episodes:[]});}
    throw new Error("unexpected "+action);
  };
  await s.mount();
  await s.switch("subtitle-tail");
  const choose=p=>p["aria-label"]==="片段一的剧本集数";
  const track=p=>p.label==="对白音轨";
  await act(async()=>{
    propsOf(s.view,choose).onChange({currentTarget:{value:"__transcribe"}});
    propsOf(s.view,track).onValueChange("2");
    propsOf(s.view,p=>p.label==="生成后自动写入").onCheckedChange(true);
    propsOf(s.view,p=>p.label==="制作内容").onChange("subtitles");
  });
  assert.equal(propsOf(s.view,choose).value,"__transcribe");
  assert.equal(propsOf(s.view,track).value,"2");
};
for(const kind of ["control","switch","refresh","reread"])run("S1-"+kind,"same project revalidation and manual choices",async s=>{
  const sent=[];
  await originalSubtitle(s,sent);
  if(kind==="switch"){
    await s.switch("assets");
    await s.switch("subtitle-tail");
  } else if(kind==="refresh"){
    await click(propsOf(s.view,p=>p["aria-label"]==="刷新时间线"));
  } else if(kind==="reread"){
    await act(async()=>{ await s.sub.scriptBinding.retry(); });
  }
  assert.equal(s.sub.error,"");
  await click(actionOf(s,"开始制作"));
  const [sentJob]=sent;
  assert.equal(sentJob.project_id,"stable");
  assert.deepEqual(sentJob.timelines,["tl"]);
  assert.equal(sentJob.script_mapping.tl,null);
  assert.equal(sentJob.dialogue_track,2);
  assert.equal(sentJob.auto_write,true);
  assert.deepEqual(sentJob.timeline_names, { tl: "片段一" });
});


for(const failure of ["recent","poll"])run("S2-"+failure,"first history failure stays visible and can be retried",async s=>{
  const jobs=["a","b"].map(job_id=>({job_id,kind:"subtitles",status:"review",episodes:[]}));
  let incident=true;
  s.api[subtitle]=async(action,payload)=>{
    if(action===failure && incident){
      incident=false;
      return {ok:false,busy:false,error:"短暂读取失败"};
    }
    if(action==="recent")return ok({jobs});
    if(action==="poll")return ok({job:jobs.find(j=>j.job_id===payload.job_id),events:[]});
    if(action==="overview")return ok(structuredClone(s.overview));
    throw new Error("Unexpected "+action);
  };
  await s.mount();
  await s.switch("subtitle-tail");
  assert.equal(s.sub.historyError,"短暂读取失败");
  if(failure==="recent"){
    await s.switch("assets");
    await s.switch("subtitle-tail");
  }else{
    await click(propsOf(s.view,p=>p.children==="重新读取任务"));
  }
  assert.equal(s.sub.job.job_id,"a");
  assert.equal(s.sub.historyError,"");
  assert.equal(s.count(subtitle,"recent"),2);
  await act(async()=>{await s.sub.openJob("b")});
  assert.equal(s.sub.job.job_id,"b");
});

for (const active of [true,false]) run("S3-"+active,"busy with no acknowledged ID recovers from actual history",async s=>{
  const fallback=s.api[subtitle];
  const job={job_id:"restored",kind:"pipeline",status:"running",episodes:[]};
  s.api[subtitle]=async(action,payload)=>{
    if(action==="start")return {ok:false,busy:true,error:"请等待当前字幕尾帧任务结束。"};
    if(action==="recent" && s.count(subtitle,"start"))return ok({jobs:active?[job]:[]},active);
    if(action==="poll")return ok({job,events:[]},true);
    if(action==="cancel")return ok({...job,status:"cancelled"});
    return fallback(action,payload);
  };
  await s.mount();
  await s.switch("subtitle-tail");
  await click(actionOf(s,"开始制作"));
  assert.ok(s.sub.recovering && !s.sub.job);
  assert.equal(actionOf(s,"安全停止").disabled,true);
  await s.fire(850);
  assert.equal(s.sub.recovering,false);
  if(active){
    assert.equal(s.sub.job.job_id,"restored");
    await click(actionOf(s,"安全停止"));
    assert.equal(s.count(subtitle,"cancel"),1);
  }
  assert.equal(s.sub.busy,false);
  assert.equal(s.sub.catalogReady,true);
});
