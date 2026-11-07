"""Browser-local drafts, isolated by the immutable review package identity."""
from __future__ import annotations


def draft_script(kind: str) -> str:
    if kind not in {"sam", "visual"}:
        raise ValueError("Unknown review kind")
    adapter = """
const identity=data.package_id;
const capture=()=>({package_id:identity,reviewer:$('reviewer').value,entries:rows,index:i});
function restore(d){
 if(d.package_id!==identity||!Array.isArray(d.entries)||d.entries.length!==rows.length||d.entries.some((r,k)=>r.id!==rows[k].id))throw Error('复核包不匹配');
 rows=rows.map((r,k)=>({...r,status:d.entries[k].status,kind:d.entries[k].kind,polygon:d.entries[k].polygon,label_precision:d.entries[k].label_precision||'unspecified'}));
 $('reviewer').value=d.reviewer||'';i=Number.isInteger(d.index)?Math.max(0,Math.min(rows.length-1,d.index)):0;show();
}
""" if kind == "sam" else """
const identity=source, fields=[...document.querySelectorAll('select[data-id]')];
const capture=()=>({source_sha256:identity,reviewer:document.getElementById('reviewer').value,rows:fields.map(s=>({id:s.dataset.id,label:s.value||null,review_complete:!!s.value}))});
function restore(d){
 if(d.source_sha256!==identity||!Array.isArray(d.rows)||d.rows.length!==fields.length||d.rows.some((r,k)=>r.id!==fields[k].dataset.id))throw Error('复核包不匹配');
 fields.forEach((s,k)=>{s.value=d.rows[k].label||'';});document.getElementById('reviewer').value=d.reviewer||'';
}
"""
    return '<script>\n(()=>{\n' + adapter + """
const key='mcs-review-draft-v1:'+identity;
const notice=document.createElement('p');notice.id='draft-status';notice.setAttribute('role','status');
document.getElementById('export').after(notice);
function save(){try{localStorage.setItem(key,JSON.stringify(capture()));notice.textContent='已自动保存到本浏览器 · '+new Date().toLocaleTimeString()+'。导出 JSON 可另存备份。';}catch(e){notice.textContent='自动保存失败，请立即导出 JSON 备份：'+e.message;}}
try{const saved=localStorage.getItem(key);if(saved){restore(JSON.parse(saved));notice.textContent='已恢复本浏览器中的草稿。';}else if(window.reviewSeed){restore(window.reviewSeed);save();}else{notice.textContent='修改后自动保存到本浏览器；清除浏览器数据会删除草稿，请导出 JSON 备份。';}}catch(e){notice.textContent='草稿恢复失败，未覆盖原草稿，请导出当前内容：'+e.message;}
document.addEventListener('input',save);document.addEventListener('change',e=>{if(e.target.type!=='file')save();});
document.addEventListener('click',e=>{if(e.target.closest('button,canvas'))save();});
document.addEventListener('review-imported',save);
})();\n</script>"""
