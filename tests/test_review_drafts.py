from __future__ import annotations

import shutil
import subprocess

import pytest

from tools.research_review_drafts import draft_script


@pytest.mark.parametrize('kind', ['sam', 'visual'])
def test_draft_roundtrip_and_storage_failure(kind, tmp_path):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node runtime required for browser draft JavaScript test')
    script = draft_script(kind).removeprefix('<script>').removesuffix('</script>')
    harness = r'''
const vm=require('vm'),assert=require('assert');const store={};
function page(identity){
 const handlers={},els={reviewer:{value:''},export:{after(n){els.notice=n;}}};
 const fields=[{dataset:{id:'one'},value:''}];
 const context={console,Date,JSON,Number,Math,Array,Error,window:{},source:identity,
 data:{package_id:identity},rows:[{id:'one',status:'unreviewed',kind:null,polygon:null}],i:0,
 $:id=>els[id],show:()=>{},
 document:{createElement:()=>({setAttribute(){}}),getElementById:id=>els[id],querySelectorAll:()=>fields,
 addEventListener:(name,fn)=>handlers[name]=fn},
 localStorage:{getItem:k=>store[k]||null,setItem:(k,v)=>store[k]=v}};
 vm.createContext(context);vm.runInContext(SCRIPT,context);
 return {context,handlers,els,fields};
}
let p=page('A');p.els.reviewer.value='tester';
p.context.rows[0].polygon=[[1,2],[3,4],[5,6]];p.context.rows[0].kind='wall';
p.fields[0].value='channel';p.handlers.input();
p=page('A');assert.equal(p.els.reviewer.value,'tester');
if(KIND==='sam'){assert.equal(p.context.rows[0].polygon.length,3);assert.equal(p.context.rows[0].status,'unreviewed');assert.equal(p.context.rows[0].kind,'wall');}
else assert.equal(p.fields[0].value,'channel');
assert.equal(page('B').els.reviewer.value,'');
p.context.localStorage.setItem=()=>{throw Error('quota');};p.handlers.input();
assert.ok(p.els.notice.textContent.includes('quota'));
'''
    import json
    path = tmp_path / 'draft.cjs'
    path.write_text('const SCRIPT='+json.dumps(script)+';const KIND='+json.dumps(kind)+';'+harness, encoding='utf-8')
    subprocess.run([node, str(path)], check=True, capture_output=True, text=True)
