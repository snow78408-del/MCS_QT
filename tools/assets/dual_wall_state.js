(function(root){
'use strict';
const clone=x=>JSON.parse(JSON.stringify(x));
function start(row){return {row:clone(row),side:row.upper_wall_points?'lower':'upper',pending:null};}
function select(state,side){if(!['upper','lower'].includes(side))throw Error('无效壁线');state.side=side;state.pending=null;}
function point(state,p,width,height){
  if(!Array.isArray(p)||p.length!==2||!p.every(Number.isFinite)||p[0]<0||p[0]>width-1||p[1]<0||p[1]>height-1)throw Error('点超出原图');
  if(!state.pending){state.pending=p.slice();return false;}
  if(Math.abs(p[0]-state.pending[0])<30)throw Error('两点沿管道方向至少相隔30像素');
  const side=state.side,points=[state.pending,p.slice()].sort((a,b)=>a[0]-b[0]);
  state.row[side+'_wall_points']=points;
  state.row[side+'_wall_visibility']='visible';
  state.row.review_complete=false;state.pending=null;
  if(side==='upper'&&!state.row.lower_wall_points)state.side='lower';
  else if(side==='lower'&&!state.row.upper_wall_points)state.side='upper';
  return true;
}
function visibility(state,side,status){
  if(!['invisible','uncertain'].includes(status))throw Error('无效可见性');
  state.row[side+'_wall_visibility']=status;state.row[side+'_wall_points']=null;
  state.row.review_complete=false;state.pending=null;
}
function validateRow(row,width,height,complete=false){
  if(typeof row.review_complete!=='boolean')throw Error('无效完成状态');
  for(const side of ['upper','lower']){
    const status=row[side+'_wall_visibility'],points=row[side+'_wall_points'];
    if(![null,'visible','uncertain','invisible'].includes(status))throw Error('无效壁线状态');
    if(status==='visible'){
      if(!Array.isArray(points)||points.length!==2||points.some(p=>!Array.isArray(p)||p.length!==2||!p.every(Number.isFinite)||p[0]<0||p[0]>width-1||p[1]<0||p[1]>height-1)||points[1][0]-points[0][0]<30)throw Error('壁线端点无效');
    }else if(points!==null)throw Error('可见性与壁线不一致');
    if(complete&&status===null)throw Error('请分别标注或说明上下内壁状态');
  }
  const a=row.upper_wall_points,b=row.lower_wall_points;
  if(a&&b){
    const lo=Math.max(a[0][0],b[0][0]),hi=Math.min(a[1][0],b[1][0]);
    if(hi-lo<30)throw Error('上下内壁需要至少30像素的共同直管段');
    const at=(s,x)=>s[0][1]+(s[1][1]-s[0][1])*(x-s[0][0])/(s[1][0]-s[0][0]);
    if([lo,hi].some(x=>at(a,x)>=at(b,x)))throw Error('上下内壁相交或顺序颠倒，请检查');
  }
  return true;
}
const api={start,select,point,visibility,validateRow};
if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.DualWall=api;
})(typeof window!=='undefined'?window:globalThis);
