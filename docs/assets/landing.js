(function(){
var $=function(s,r){return (r||document).querySelector(s)},all=function(s,r){return [].slice.call((r||document).querySelectorAll(s))};
var still=matchMedia("(prefers-reduced-motion: reduce)").matches,small=innerWidth<900,TILT=.268;   // the slant of the bars in the logo
function play(v){var p=v.play();if(p)p.catch(function(){})}
/* the bar at the top turns to paper once the film is behind it */
var bar=$(".top"),paper=[".cloud",".whatif",".build",".ways-in",".speed"].map(function(s){return $(s)});
var night=$(".scenes"),blue=$(".install");
function under(e){var r=e.getBoundingClientRect();return r.top<64&&r.bottom>40}
function top(){bar.classList.toggle("paper",paper.some(under));bar.classList.toggle("night",under(night));bar.classList.toggle("blue",under(blue))}

/* one drive in four kinds of weather */
var film=$(".film"),held=still,hold=$(".hold"),turn=0;
function sky(name){var a=$(".now",film),b=$('[data-sky="'+name+'"]',film),mine=++turn;if(a===b)return;
  all(".skies [data-sky]").forEach(function(k){k.setAttribute("aria-pressed",k.dataset.sky===name)});
  if(!b.src){b.poster="assets/video/hero_"+name+".jpg";b.src="assets/video/hero_"+name+".mp4";b.load()}
  function go(){if(mine!==turn)return;var t=a.currentTime;function show(){if(mine!==turn)return;all("video",film).forEach(function(v){v.classList.remove("next","was")});a.classList.remove("now");a.classList.add("was");b.classList.add("now","next");if(!held)play(b);
      setTimeout(function(){if(mine===turn){b.classList.remove("next");a.classList.remove("was");a.pause()}},still?0:1150)}
    if(Math.abs(b.currentTime-t)<.05)show();else{b.addEventListener("seeked",show,{once:true});b.currentTime=t}}
  if(b.readyState>1)go();else b.addEventListener("loadeddata",go,{once:true})}
all(".skies [data-sky]").forEach(function(k){k.onclick=function(){sky(k.dataset.sky)}});
function holding(){hold.textContent=held?"Play":"Pause";hold.setAttribute("aria-pressed",held);var v=$(".now",film);held?v.pause():play(v)}
hold.onclick=function(){held=!held;holding()};holding();

/* films run only while they are on the screen */
var seen=new IntersectionObserver(function(l){l.forEach(function(e){var v=e.target;if(e.isIntersecting&&!still)play(v);else v.pause()})},{threshold:.35});all("[data-play]").forEach(function(v){if(still)v.controls=true;seen.observe(v)});
new IntersectionObserver(function(l){if(held)return;var v=$(".now",film);l[0].isIntersecting?play(v):v.pause()}).observe($(".hero"));

/* six layers of one film, cut into slanted bands that open and close with the scroll */
var box=$(".layers"),cv=$("#bands"),cx=cv.getContext("2d"),stack=$("#stack"),says=all(".say"),picks=all(".pick button"),near=false,shown=-1,N=6,pic=new Image();
pic.onload=draw;pic.src="assets/video/layers_small.jpg";stack.src="assets/video/layers"+(small?"_small":"")+".mp4";
function edges(s){var e=[],i;s=Math.max(0,Math.min(N,s));var a=Math.floor(s),f=s-a;f=f<.5?4*f*f*f:1-Math.pow(-2*f+2,3)/2;
  function at(k){for(var r=[],i=0;i<=N;i++)r.push(k===0?i/N:i<k?0:1);return r}
  var p=at(a),q=at(Math.min(N,a+1));for(i=0;i<=N;i++)e.push(p[i]+(q[i]-p[i])*f);return e}
function where(){var r=box.getBoundingClientRect(),t=-r.top/(r.height-innerHeight)*(N+1);t=Math.max(0,Math.min(N+.999,t));var k=Math.floor(t),f=t-k;return {k:k,s:Math.min(N,k+(f>.6?(f-.6)/.4:0))}}   // each layer rests a while before the next one comes
function draw(){var w=cv.clientWidth,h=cv.clientHeight,d=Math.min(devicePixelRatio||1,small?2:1.5);if(!w)return;if(cv.width!==Math.round(w*d)||cv.height!==Math.round(h*d)){cv.width=Math.round(w*d);cv.height=Math.round(h*d)}
  var W=cv.width,H=cv.height,p=where(),e=edges(p.s),src=stack.readyState>1?stack:pic,sw=(src.videoWidth||src.naturalWidth)/2,sh=(src.videoHeight||src.naturalHeight)/3;if(!sw)return;
  var z=Math.max(W/sw,H/sh),cw=W/z,ch=H/z,ox=(sw-cw)/2,oy=(sh-ch)/2,lean=TILT*H,span=W+lean,i;
  function x(u,y){return u*span-lean*y}
  for(i=0;i<N;i++){if(e[i+1]-e[i]<.0005)continue;var sx=(i%2)*sw,sy=(i/2|0)*sh;cx.save();cx.beginPath();cx.moveTo(x(e[i],0),0);cx.lineTo(x(e[i+1],0),0);cx.lineTo(x(e[i+1],1),H);cx.lineTo(x(e[i],1),H);cx.clip();cx.drawImage(src,sx+ox+.5,sy+oy+.5,cw-1,ch-1,0,0,W,H);cx.restore()}
  cx.strokeStyle="#fff";cx.lineWidth=Math.max(3,W/420);for(i=1;i<N;i++)if(e[i]>.001&&e[i]<.999){cx.beginPath();cx.moveTo(x(e[i],0),0);cx.lineTo(x(e[i],1),H);cx.stroke()}
  var k=Math.round(p.s);if(k!==shown){shown=k;says.forEach(function(s,i){s.classList.toggle("now",i===k)});picks.forEach(function(b,i){b.setAttribute("aria-current",i===k)});if(small)picks[k].parentNode.scrollTo({left:picks[k].offsetLeft-60})}}
function loop(){if(!near)return;draw();requestAnimationFrame(loop)}
new IntersectionObserver(function(l){var on=l[0].isIntersecting;if(on&&!near){near=true;if(!still)play(stack);loop()}else if(!on){near=false;stack.pause()}},{rootMargin:"30%"}).observe(box);
picks.forEach(function(b,i){b.onclick=function(){scrollTo({top:box.offsetTop+(box.offsetHeight-innerHeight)*(i+.3)/(N+1),behavior:still?"auto":"smooth"})}});
addEventListener("scroll",top,{passive:true});addEventListener("resize",function(){draw();top()});top();draw();

/* the point cloud */
var pc=$("#points"),begun=false;
new IntersectionObserver(function(l,o){if(l[0].isIntersecting&&!begun){begun=true;o.disconnect();var s=document.createElement("script");s.src="assets/cloud.js";s.onload=cloud;document.head.appendChild(s)}},{rootMargin:"60%"}).observe(pc);
function cloud(){var gl=pc.getContext("webgl",{antialias:true,alpha:true});if(!gl||!window.CLOUD)return;
  var raw=atob(window.CLOUD),u8=new Uint8Array(raw.length),i;for(i=0;i<raw.length;i++)u8[i]=raw.charCodeAt(i);window.CLOUD=null;var v=new Int16Array(u8.buffer),n=v.length/4;
  var a=new Float32Array(n*4);for(i=0;i<n;i++){a[4*i]=v[i]/100;a[4*i+1]=v[n+i]/100;a[4*i+2]=v[2*n+i]/100;a[4*i+3]=v[3*n+i]}
  function sh(t,s){var o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o}
  var P=gl.createProgram();gl.attachShader(P,sh(gl.VERTEX_SHADER,"attribute vec4 p;uniform mat4 m;uniform float s,r,by;varying vec4 c;void main(){float k=mod(p.w,16.),l=floor(p.w/16.)/120.;vec3 a;"+
    "if(by<.5)a=k<.5?vec3(.62,.67,.77):k<1.5?vec3(.55,.52,.68):k<2.5?vec3(.27,.34,.50):k<3.5?vec3(.5,.42,.36):k<4.5?vec3(.16,.55,.38):k<5.5?vec3(.45,.62,.33):k<6.5?vec3(.93,.42,.02):vec3(.12,.24,.90);"+
    "else{float h=by<1.5?clamp((p.z+2.2)/15.,0.,1.):clamp(l*1.5,0.,1.);a=h<.5?mix(vec3(.62,.70,.90),vec3(.12,.24,.85),h*2.):mix(vec3(.12,.24,.85),vec3(.98,.60,.03),h*2.-1.);}"+
    "gl_Position=m*vec4(p.xyz,1.);float d=length(p.xy-vec2(20.,0.));float e=smoothstep(r,r-14.,d);gl_PointSize=s*(k>5.5?1.35:1.)*clamp(70./gl_Position.w,.8,3.2);c=vec4(mix(a,vec3(.933,.945,.969),clamp((gl_Position.w-50.)/150.,0.,.75)),e);}"));
  gl.attachShader(P,sh(gl.FRAGMENT_SHADER,"precision mediump float;varying vec4 c;void main(){if(c.a<.02||length(gl_PointCoord-.5)>.5)discard;gl_FragColor=vec4(c.rgb*c.a,c.a);}"));gl.linkProgram(P);gl.useProgram(P);
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,a,gl.STATIC_DRAW);gl.enableVertexAttribArray(0);gl.bindAttribLocation(P,0,"p");gl.linkProgram(P);gl.useProgram(P);gl.vertexAttribPointer(0,4,gl.FLOAT,false,0,0);
  var U={};["m","s","r","by"].forEach(function(k){U[k]=gl.getUniformLocation(P,k)});gl.enable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
  var yaw=2.05,pitch=.36,far=66,by=0,reach=still?200:0,drag=null,own=still,on=false,last=0;
  function frame(t){if(!on)return;var dt=Math.min(50,t-last||16);last=t;if(!own)yaw+=dt*.00009;if(reach<200)reach+=dt*.055;paint();if(!own||reach<200||drag)requestAnimationFrame(frame);else on=null}
  function paint(){var d=Math.min(devicePixelRatio||1,2),w=Math.round(pc.clientWidth*d),h=Math.round(pc.clientHeight*d);if(pc.width!==w||pc.height!==h){pc.width=w;pc.height=h}gl.viewport(0,0,w,h);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    var cp=Math.cos(pitch),sp=Math.sin(pitch),cy=Math.cos(yaw),sy=Math.sin(yaw),T=[24,0,2],dir=[cp*cy,cp*sy,sp],E=[T[0]+far*dir[0],T[1]+far*dir[1],T[2]+far*dir[2]],R=[-sy,cy,0],Q=[-sp*cy,-sp*sy,cp],f=1/Math.tan(.36),as=w/h,g=as<1?f*Math.max(.62,as):f,n0=1,f0=400;
    var dot=function(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]},A=(f0+n0)/(n0-f0),B=2*f0*n0/(n0-f0),ze=-dot(dir,E);
    var o=as>1.2?.3:0;   // on wide screens the text stands on the left
    gl.uniformMatrix4fv(U.m,false,new Float32Array([g/as*R[0]-o*dir[0],g*Q[0],A*dir[0],-dir[0],g/as*R[1]-o*dir[1],g*Q[1],A*dir[1],-dir[1],g/as*R[2]-o*dir[2],g*Q[2],A*dir[2],-dir[2],-g/as*dot(R,E)-o*ze,-g*dot(Q,E),A*ze+B,-ze]));
    gl.uniform1f(U.s,1.7*d);gl.uniform1f(U.r,reach);gl.uniform1f(U.by,by);gl.drawArrays(gl.POINTS,0,n)}
  function wake(){if(!on){on=true;last=0;requestAnimationFrame(frame)}}
  new IntersectionObserver(function(l){if(l[0].isIntersecting)wake();else on=false},{threshold:.15}).observe(pc);
  pc.onpointerdown=function(e){drag=[e.clientX,e.clientY];own=true;pc.setPointerCapture(e.pointerId);wake()};
  pc.onpointermove=function(e){if(!drag)return;yaw-=(e.clientX-drag[0])*.006;pitch=Math.max(.06,Math.min(1.5,pitch+(e.clientY-drag[1])*.005));drag=[e.clientX,e.clientY]};
  pc.onpointerup=pc.onpointercancel=function(){drag=null};
  pc.onkeydown=function(e){var k={ArrowLeft:[.12,0],ArrowRight:[-.12,0],ArrowUp:[0,.08],ArrowDown:[0,-.08]}[e.key];if(k){e.preventDefault();own=true;yaw+=k[0];pitch=Math.max(.06,Math.min(1.5,pitch+k[1]));paint()}};
  all(".tint button").forEach(function(b){b.onclick=function(){by=+b.dataset.by;all(".tint button").forEach(function(o){o.setAttribute("aria-pressed",o===b)});paint()}});
  addEventListener("resize",paint)}

/* a picture for each idea */
var frameBox=$(".build-pic"),ideas=all(".build a[data-img]");
function show(a){if(a.classList.contains("on"))return;ideas.forEach(function(o){o.classList.toggle("on",o===a)});var i=new Image();i.alt="";i.onload=function(){if(!a.classList.contains("on"))return;i.className="in";frameBox.appendChild(i);setTimeout(function(){all("img",frameBox).slice(0,-1).forEach(function(o){o.remove()})},700)};i.src=a.dataset.img}
ideas[0].classList.add("on");ideas.forEach(function(a){a.addEventListener("pointerenter",function(){show(a)});a.addEventListener("focus",function(){show(a)})});
})();
