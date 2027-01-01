(function(){
var $=function(s,r){return (r||document).querySelector(s)},all=function(s,r){return [].slice.call((r||document).querySelectorAll(s))};
var still=matchMedia("(prefers-reduced-motion: reduce)").matches,small=innerWidth<900,TILT=.268;   // the slant of the bars in the logo
/* each film comes twice: sharp AV1 for wide screens, H.264 for the others. A first visit is often called 3g before anything was measured, so only 2g counts as slow */
var net=navigator.connection||{},av1=document.createElement("video").canPlayType('video/mp4; codecs="av01.0.12M.08"')==="probably",wide=av1&&innerWidth*(devicePixelRatio||1)>1500&&!net.saveData&&!/2g/.test(net.effectiveType);
function reel(n){return "assets/video/"+n+(wide?"_wide":"")+".mp4"}
addEventListener("error",function(e){var v=e.target;if(v.tagName==="VIDEO"&&/_wide/.test(v.src)){wide=false;v.src=v.src.replace("_wide","");v.load();if(!v.paused||v.classList.contains("now"))play(v)}},true);
function play(v){if(!v.getAttribute("src")&&v.dataset.film)v.src=reel(v.dataset.film);var p=v.play();if(p)p.catch(function(){})}
/* the artifact viewer blocks downloads from the page itself, so there the files come from the website */
if(/claude/.test(location.hostname))all(".take").forEach(function(a){a.href="https://anhduckkzz.github.io/streetloom/"+a.getAttribute("href");a.target="_blank";a.rel="noopener"});
/* the session of an agent: each call shows what the city looked like after it */
(function(){var b=all(".talk button"),p=all(".seen img");b.forEach(function(x,i){x.onclick=function(){b.forEach(function(y,k){y.setAttribute("aria-pressed",k===i);p[k].classList.toggle("now",k===i)})}})})();
/* the bar at the top turns to paper once the film is behind it */
var bar=$(".top"),paper=[".sheet",".agent",".atlas",".seat",".formats",".whatif",".build",".speed"].map(function(s){return $(s)});
var night=[".rig",".scenes",".ways-in",".install"].map(function(s){return $(s)});
function under(e){var r=e.getBoundingClientRect();return r.top<66&&r.bottom>66}
function top(){bar.classList.toggle("paper",paper.some(under));bar.classList.toggle("night",night.some(under)||$(".rig").getBoundingClientRect().top<130&&$(".rig").getBoundingClientRect().top>0);}

/* one drive in four kinds of weather: the other three are loaded early and run along while the pointer is near, so a press shows at once */
var film=$(".film"),skies=$(".skies"),turn=0,close=false;
function each(f){all("video",film).forEach(f)}
function fetchSky(v){if(v.getAttribute("src"))return;v.poster="assets/video/drive2_"+v.dataset.sky+".webp";v.preload="auto";v.src=reel("drive2_"+v.dataset.sky)}
function level(v,t){if(Math.abs(v.currentTime-t)>.09&&!v.seeking)v.currentTime=t}
function follow(v){fetchSky(v);var go=function(){level(v,$(".now",film).currentTime)};if(v.readyState>0)go();else v.addEventListener("loadedmetadata",go,{once:true});play(v)}
function sky(name){var a=$(".now",film),b=$('[data-sky="'+name+'"]',film),mine=++turn;if(a===b)return;
  all("[data-sky]",skies).forEach(function(k){k.setAttribute("aria-pressed",k.dataset.sky===name)});
  follow(b);each(function(v){v.classList.remove("next","was")});a.classList.remove("now");a.classList.add("was");b.classList.add("now","next");
  setTimeout(function(){if(mine!==turn)return;b.classList.remove("next");a.classList.remove("was");if(!close)a.pause()},still?0:720)}
function near4(){if(close)return;close=true;each(function(v){if(!v.classList.contains("now"))follow(v)})}
["pointerenter","focusin","pointerdown"].forEach(function(n){skies.addEventListener(n,near4)});
skies.addEventListener("pointerleave",function(){close=false;each(function(v){if(!v.classList.contains("now")&&!v.classList.contains("was"))v.pause()})});
all("[data-sky]",skies).forEach(function(k){k.onpointerdown=k.onclick=function(){sky(k.dataset.sky)}});
$(".now",film).addEventListener("playing",function(){if(!net.saveData)setTimeout(function(){each(fetchSky);stack.preload="auto"},400)},{once:true});
play($(".now",film));

/* films run only while they are on the screen */
var seen=new IntersectionObserver(function(l){l.forEach(function(e){var v=e.target;if(e.isIntersecting)play(v);else v.pause()})},{threshold:.35});all("[data-play]").forEach(function(v){seen.observe(v)});
new IntersectionObserver(function(l){var v=$(".now",film);l[0].isIntersecting?play(v):v.pause()}).observe($(".hero"));

/* five layers of one film, cut into slanted bands that open and close with the scroll */
var box=$(".layers"),cv=$("#strata"),cx=cv.getContext("2d"),stack=$("#stack"),says=all(".say"),picks=all(".pick button"),near=false,shown=-1,N=5,pic=new Image();
pic.onload=draw;pic.src="assets/video/strata2.webp";
/* the sharp one holds five pictures of 2048 x 1152: only where the graphics card can decode it */
function layered(big){stack.src="assets/video/strata2"+(big?"_wide":"")+".mp4";if(near)play(stack)}
if(wide&&navigator.mediaCapabilities)navigator.mediaCapabilities.decodingInfo({type:"file",video:{contentType:'video/mp4; codecs="av01.0.16M.08"',width:4096,height:3456,bitrate:3e7,framerate:24}}).then(function(r){layered(r.smooth&&r.powerEfficient)},function(){layered(false)});else layered(false);
function edges(s){var e=[],i;s=Math.max(0,Math.min(N,s));var a=Math.floor(s),f=s-a;f=f<.5?4*f*f*f:1-Math.pow(-2*f+2,3)/2;
  function at(k){for(var r=[],i=0;i<=N;i++)r.push(k===0?i/N:i<k?0:1);return r}
  var p=at(a),q=at(Math.min(N,a+1));for(i=0;i<=N;i++)e.push(p[i]+(q[i]-p[i])*f);return e}
function where(){var r=box.getBoundingClientRect(),t=-r.top/(r.height-innerHeight)*(N+1);t=Math.max(0,Math.min(N+.999,t));var k=Math.floor(t),f=t-k;return {k:k,s:Math.min(N,k+(f>.6?(f-.6)/.4:0))}}   // each layer rests a while before the next one comes
function draw(){var w=cv.clientWidth,h=cv.clientHeight,d=Math.min(devicePixelRatio||1,2);if(!w)return;if(cv.width!==Math.round(w*d)||cv.height!==Math.round(h*d)){cv.width=Math.round(w*d);cv.height=Math.round(h*d)}
  var W=cv.width,H=cv.height,p=where(),e=edges(p.s),src=stack.readyState>1?stack:pic,sw=(src.videoWidth||src.naturalWidth)/2,sh=(src.videoHeight||src.naturalHeight)/3;if(!sw)return;
  var z=Math.max(W/sw,H/sh),cw=W/z,ch=H/z,ox=(sw-cw)/2,oy=(sh-ch)/2,lean=TILT*H,span=W+lean,i;
  function x(u,y){return u*span-lean*y}
  for(i=0;i<N;i++){if(e[i+1]-e[i]<.0005)continue;var sx=(i%2)*sw,sy=(i/2|0)*sh;cx.save();cx.beginPath();cx.moveTo(x(e[i],0),0);cx.lineTo(x(e[i+1],0),0);cx.lineTo(x(e[i+1],1),H);cx.lineTo(x(e[i],1),H);cx.clip();cx.drawImage(src,sx+ox+.5,sy+oy+.5,cw-1,ch-1,0,0,W,H);cx.restore()}
  cx.strokeStyle="#fff";cx.lineWidth=Math.max(3,W/420);for(i=1;i<N;i++)if(e[i]>.001&&e[i]<.999){cx.beginPath();cx.moveTo(x(e[i],0),0);cx.lineTo(x(e[i],1),H);cx.stroke()}
  var k=Math.round(p.s);if(k!==shown){shown=k;says.forEach(function(s,i){s.classList.toggle("now",i===k)});picks.forEach(function(b,i){b.setAttribute("aria-current",i===k)});if(small)picks[k].parentNode.scrollTo({left:picks[k].offsetLeft-60})}}
function loop(){if(!near)return;draw();requestAnimationFrame(loop)}
new IntersectionObserver(function(l){var on=l[0].isIntersecting;if(on&&!near){near=true;play(stack);loop()}else if(!on){near=false;stack.pause()}},{rootMargin:"30%"}).observe(box);
picks.forEach(function(b,i){b.onclick=function(){scrollTo({top:box.offsetTop+(box.offsetHeight-innerHeight)*(i+.3)/(N+1),behavior:still?"auto":"smooth"})}});
addEventListener("scroll",top,{passive:true});addEventListener("resize",function(){draw();top()});top();draw();

/* one drive through the cameras of four research cars: what each of them hands to a program, read from env.reset() of that car */
var eyes=$(".eyes"),cars=$(".cars"),ANSWERS={nuscenes:[["rgb","6 x 1600 x 900"],["lidar","34,688","points"],["radar","5 x 125","points"]],waymo:[["rgb","3 x 1920 x 1280"],["","2 x 1920 x 886"],["lidar","409,600","points from 5 devices"]],argoverse2:[["rgb","1 x 1550 x 2048"],["","8 x 2048 x 1550"],["lidar","115,200","points from 2 devices"]],kitti360:[["rgb","2 x 1408 x 376"],["","2 x 1400 x 1400","fisheye"],["lidar","131,253","points from 2 devices"]]},onRig=false,alongside=false;
function seat(k){return $('[data-car="'+k+'"] video',eyes)}
function answer(k){$("#answer").innerHTML='<b>&gt;&gt;&gt; env = streetloom.make(rig="'+k+'")\n&gt;&gt;&gt; obs = env.reset()</b>'+ANSWERS[k].map(function(r){return "\n"+(r[0]+"        ").slice(0,8)+"<i>"+r[1]+"</i>"+(r[2]?"  "+r[2]:"")}).join("")}
function along(v){var now=$(".now video",eyes);if(v===now)return;var go=function(){level(v,now.currentTime)};if(v.readyState>0)go();else v.addEventListener("loadedmetadata",go,{once:true});play(v)}
function mount(k){var old=$(".now",eyes),f=$('[data-car="'+k+'"]',eyes);if(old===f)return;along(f.firstChild);old.classList.remove("now");f.classList.add("now");if(!alongside)old.firstChild.pause();all("button",cars).forEach(function(b){b.setAttribute("aria-pressed",b.dataset.rig===k)});answer(k)}
all("button",cars).forEach(function(b){b.onpointerdown=b.onclick=function(){mount(b.dataset.rig)}});
["pointerenter","focusin"].forEach(function(n){cars.addEventListener(n,function(){alongside=true;all("video",eyes).forEach(along)})});
function rest(){alongside=false;all("figure:not(.now) video",eyes).forEach(function(v){v.pause()})}
cars.addEventListener("pointerleave",rest);cars.addEventListener("focusout",rest);
new IntersectionObserver(function(l){onRig=l[0].isIntersecting;if(onRig)play($(".now video",eyes));else all("video",eyes).forEach(function(v){v.pause()})},{threshold:.15}).observe(eyes);answer("nuscenes");
$(".now video",eyes).addEventListener("playing",function(){if(!net.saveData)all("video",eyes).forEach(function(v){if(!v.getAttribute("src")){v.preload="auto";v.src=reel(v.dataset.film)}})},{once:true});   // the others wait ready, so that a press shows at once

/* five maps of one junction: flat sheets in space that part with the scroll. The city and the lanes are one film, so their cars are the same cars */
var hall=$(".atlas"),map=$("#atlas"),parts=all(".part"),rungs=all(".rungs button"),reel5=document.createElement("video"),M=5,step=-1,lit=false;
reel5.muted=reel5.loop=reel5.playsInline=true;reel5.setAttribute("playsinline","");reel5.preload="none";
function stop(n,el){var r=el.getBoundingClientRect(),t=Math.max(0,Math.min(n-.001,-r.top/(r.height-innerHeight)*n)),k=Math.floor(t),f=t-k;return Math.min(n-1,k+(f>.55?(f-.55)/.45:0))}   // rests a while on every step
function atlas(){var gl=location.protocol==="file:"?null:map.getContext("webgl2",{antialias:true,alpha:true,premultipliedAlpha:true}),both,S,U={},leaves,last=-1,mx=0,my=0,wx=0,wy=0;
  reel5.src=reel("atlas2");reel5.addEventListener("error",function(){if(/_wide/.test(reel5.src)){reel5.src="assets/video/atlas2.mp4";play(reel5)}});
  if(gl)brush();else leaves=paper();
  /* without WebGL, and from a file, where it may not read pictures: the same sheets as elements of the page */
  function paper(){var top=reel5,low=reel5.cloneNode(),pile=document.createElement("div");pile.className="pile";low.src=top.src;low.muted=true;map.after(pile);map.style.display="none";
    top.addEventListener("timeupdate",function(){if(Math.abs(low.currentTime-top.currentTime)>.15)low.currentTime=top.currentTime});
    return ["source",low,"paint","survey2",top].map(function(x,i){var e=document.createElement("div"),c=x;if(typeof x==="string"){c=new Image();c.alt="";c.src="assets/img/atlas_"+x+".webp"}else{c.poster="assets/video/atlas2.webp";c.className=x===low?"half low":"half";c.removeAttribute("hidden");if(x===low)new IntersectionObserver(function(l){l[0].isIntersecting?play(low):low.pause()}).observe(hall)}e.appendChild(c);pile.appendChild(e);return e})}
  function brush(){
  function sh(t,c){var o=gl.createShader(t);gl.shaderSource(o,c);gl.compileShader(o);return o}
  var P=gl.createProgram();gl.attachShader(P,sh(gl.VERTEX_SHADER,"#version 300 es\nin vec2 p;uniform mat4 m;uniform vec2 r;out vec2 u,e;void main(){e=p*.5+.5;u=vec2(e.x,mix(r.x,r.y,1.-e.y));gl_Position=m*vec4(p.x*1.6,p.y,0,1);}"));
  gl.attachShader(P,sh(gl.FRAGMENT_SHADER,"#version 300 es\nprecision highp float;in vec2 u,e;uniform sampler2D t;uniform float a;out vec4 c;void main(){vec2 q=(abs(e-.5)-.5)*vec2(3.2,2.)+.03;float d=length(max(q,0.))+min(max(q.x,q.y),0.)-.03,w=fwidth(d);float in_=1.-smoothstep(-w,w,d);vec3 x=mix(texture(t,u).rgb,vec3(.62,.67,.73),.75*smoothstep(-2.6*w,-1.2*w,d));c=vec4(x,1.)*in_*a;}"));
  gl.linkProgram(P);gl.useProgram(P);gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);var L=gl.getAttribLocation(P,"p");gl.enableVertexAttribArray(L);gl.vertexAttribPointer(L,2,gl.FLOAT,false,0,0);
  ["m","r","a"].forEach(function(k){U[k]=gl.getUniformLocation(P,k)});gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
  var fine=gl.getExtension("EXT_texture_filter_anisotropic"),most=fine?Math.min(8,gl.getParameter(fine.MAX_TEXTURE_MAX_ANISOTROPY_EXT)):1;
  function sheet(){var t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array([20,24,30,255]));gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);if(fine)gl.texParameterf(gl.TEXTURE_2D,fine.TEXTURE_MAX_ANISOTROPY_EXT,most);gl.generateMipmap(gl.TEXTURE_2D);return t}
  function still5(n){var t=sheet(),i=new Image();i.onload=function(){try{fill(t,i)}catch(e){}paint5()};i.src=n;return t}
  both=still5("assets/video/atlas2.webp");S=[[still5("assets/img/atlas_source.webp"),0,1],[both,.5,1],[still5("assets/img/atlas_paint.webp"),0,1],[still5("assets/img/atlas_survey2.webp"),0,1],[both,0,.5]]}
  function fill(t,x){gl.bindTexture(gl.TEXTURE_2D,t);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,x);gl.generateMipmap(gl.TEXTURE_2D)}
  map.parentNode.addEventListener("pointermove",function(e){wx=e.clientX/innerWidth-.5;wy=e.clientY/innerHeight-.5});
  /* what lies under the pointer on the lanes and on the signs: rows of env.map, read from the same junction.xodr that the page gives away */
  var J=window.JUNCTION,found=$("#found"),board=map.parentNode,flat=null,pick=0,held=0,turns=0,SETS=J?{2:J.lanes.filter(function(l){return l.turn!=="none"}).concat(J.lanes.filter(function(l){return l.turn==="none"})).map(function(l){return {k:"lane",r:l}}),3:J.lights.map(function(l){return {k:"light",r:l}}).concat(J.crossings.map(function(c){return {k:"crossing",r:c}}))}:{};
  function lane(n){return J.lanes.filter(function(l){return l.id===n})[0]}
  function band(p,w){var L=[],R=[];p.forEach(function(a,i){var b=p[Math.max(0,i-1)],c=p[Math.min(p.length-1,i+1)],x=(c[0]-b[0])*1.6,y=c[1]-b[1],n=Math.hypot(x,y)||1;L.push([a[0]-y/n*w/2,a[1]+x/n*w/2*1.6]);R.unshift([a[0]+y/n*w/2,a[1]-x/n*w/2*1.6])});return L.concat(R)}
  function disc(a,r){for(var o=[],i=0;i<28;i++)o.push([a[0]+r*Math.cos(i*Math.PI/14),a[1]+r*1.6*Math.sin(i*Math.PI/14)]);return o}
  function show(p){var m=flat;return "M"+p.map(function(a){var x=(2*a[0]-1)*1.6,y=1-2*a[1],w=m[2][0]*x+m[2][1]*y+m[2][2];return ((m[0][0]*x+m[0][1]*y+m[0][2])/w*.5+.5)*board.clientWidth+","+(.5-(m[1][0]*x+m[1][1]*y+m[1][2])/w*.5)*board.clientHeight}).join("L")+"Z"}
  function spot(e){var b=board.getBoundingClientRect(),X=2*(e.clientX-b.left)/b.width-1,Y=1-2*(e.clientY-b.top)/b.height,m=flat,a=m[0][0]-X*m[2][0],c=m[0][1]-X*m[2][1],e1=X*m[2][2]-m[0][2],d=m[1][0]-Y*m[2][0],f=m[1][1]-Y*m[2][1],e2=Y*m[2][2]-m[1][2],q=a*f-c*d;return [((e1*f-c*e2)/q/1.6+1)/2,(1-(a*e2-e1*d)/q)/2]}
  function away(p,a){var o=9;for(var i=0;i<p.length;i++){var b=p[i],c=p[Math.min(i+1,p.length-1)],x=(c[0]-b[0]),y=(c[1]-b[1])/1.6,u=a[0]-b[0],v=(a[1]-b[1])/1.6,t=Math.max(0,Math.min(1,(u*x+v*y)/(x*x+y*y||1)));o=Math.min(o,Math.hypot(u-t*x,v-t*y))}return o}
  function word(n,v,s){return "\n"+(n+"              ").slice(0,13)+"<i>"+v+"</i>"+(s?"  "+s:"")}
  function choose(n){var S=SETS[step];if(!S)return;pick=(n+S.length)%S.length;var it=S[pick],r=it.r,pre=$(".part.now [data-row]"),list=function(a){return "["+a.join(", ")+"]"};if(!pre)return;
    pre.innerHTML=it.k==="lane"?"<b>&gt;&gt;&gt; env.map.lanes["+r.id+"]</b>"+word("turn",'"'+r.turn+'"')+word("rule",'"'+r.rule+'"')+word("speed_limit",r.speed_limit,"m/s")+word("width",r.width,"m")+word("next",list(r.next)):
      it.k==="light"?"<b>&gt;&gt;&gt; env.map.governs["+r.id+"]</b>\n<i>"+list(r.governs)+"</i>\n"+r.governs.map(function(k){return lane(k)?"lane "+k+" goes "+lane(k).turn:""}).join("\n"):
      "<b>&gt;&gt;&gt; env.map.crossings["+r.id+"]</b>"+word("lanes",list(r.lanes))+"\n"+r.lanes.map(function(k){return "crosses lane "+k}).join("\n");pre.innerHTML+='\n<b>&gt;&gt;&gt; env.map.save("'+pre.dataset.row+'")</b>'}
  function mark(s){var on=SETS[step]&&flat&&Math.abs(s-step)<.04;board.classList.toggle("asks-you",!!on);if(!on){if(found.firstChild)found.textContent="";return}
    var it=SETS[step][pick]||SETS[step][0],r=it.r,w=J.w*.8,to=it.k==="lane"?r.next:it.k==="light"?r.governs:r.lanes,h="";to.forEach(function(k){if(lane(k))h+='<path class="to" d="'+show(band(lane(k).p,w))+'"/>'});
    h+='<path class="on" d="'+show(it.k==="lane"?band(r.p,w):it.k==="light"?disc(r.p[0],.013):r.p)+'"/>';h='<clipPath id="sheet"><path d="'+show([[0,0],[1,0],[1,1],[0,1]])+'"/></clipPath><g clip-path="url(#sheet)">'+h+"</g>";if(h!==found.last||!found.firstChild){found.last=h;found.innerHTML=h}}
  function aim(e){var S=SETS[step];if(!S||!flat||e.target.closest(".part a,.part pre,.rungs"))return;var a=spot(e),best=.025,n=-1;S.forEach(function(it,i){var d=it.k==="crossing"?Math.max(0,away([[(it.r.p[0][0]+it.r.p[3][0])/2,(it.r.p[0][1]+it.r.p[3][1])/2],[(it.r.p[1][0]+it.r.p[2][0])/2,(it.r.p[1][1]+it.r.p[2][1])/2]],a)-.008):away(it.r.p,a);if(d<best){best=d;n=i}});if(n>=0){held=performance.now();if(n!==pick)choose(n)}}
  board.addEventListener("pointermove",aim);board.addEventListener("pointerdown",aim);
  map.addEventListener("keydown",function(e){var d=e.key==="ArrowRight"?1:e.key==="ArrowLeft"?-1:0;if(d&&SETS[step]){e.preventDefault();held=performance.now()+2e4;choose(pick+d)}});
  if(!still)setInterval(function(){if(lit&&SETS[step]&&performance.now()-held>5000&&performance.now()-turns>1500)choose(pick+1)},2600);   // goes from one to the next until somebody points
  /* where sheet i lies when step k is shown: height, tilt, turn, size, how much of it can be seen */
  function pose(i,k){if(!k)return [(i-2)*.47+.1,1.13,-.5,.8-.02*(2-i),1];var d=i-(k-1);return d===0?[.04,.72,-.26,1.2,1]:d>0?[.5+.75*d,.95,-.4,1.05,0]:[.04+.42*d,.76,-.28,1.13,d<-1||innerWidth<innerHeight?0:.2]}
  function paint5(){var d=gl?Math.min(devicePixelRatio||1,2):1,w=Math.round(map.parentNode.clientWidth*d),h=Math.round(map.parentNode.clientHeight*d);if(!w)return;if(gl&&(map.width!==w||map.height!==h)){map.width=w;map.height=h}
    var s=stop(M+1,hall),k=Math.floor(s),f=s-k,as=w/h,tall=as<1;f=f*f*(3-2*f);if(gl){gl.viewport(0,0,w,h);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT)}
    if(gl&&reel5.readyState>1&&reel5.currentTime!==last){last=reel5.currentTime;try{fill(both,reel5)}catch(e){}}
    mx+=(wx-mx)*.07;my+=(wy-my)*.07;var g=1/Math.tan(.3),D=tall?7.2/Math.max(.46,as)*.74:Math.max(7.1,12.4/as),ox=tall?0:.4,oy=tall?.34:.03;
    for(var i=0;i<M;i++){var A=pose(i,k),B=pose(i,Math.min(M,k+1)),v=A.map(function(x,n){return x+(B[n]-x)*f});if(leaves){leaves[i].style.visibility=v[4]<.004?"hidden":"visible";leaves[i].style.opacity=v[4]}if(v[4]<.004)continue;
      var t=v[1]+my*.12,z=v[2]+mx*.22,ct=Math.cos(t),st=Math.sin(t),cz=Math.cos(z),sz=Math.sin(z),q=v[3]*(tall?1-.2*Math.min(1,s):1),X=[q*cz,q*sz*ct,-q*sz*st*1],Y=[-q*sz,q*cz*ct,-q*cz*st],Z=[0,0,0],T=[0,v[0],-D];
      if(i===Math.round(s)-1){var fx=[g/as*X[0]-ox*X[2],g*X[1]-oy*X[2],-X[2]],fy=[g/as*Y[0]-ox*Y[2],g*Y[1]-oy*Y[2],-Y[2]],ft=[-ox*T[2],g*T[1]-oy*T[2],-T[2]];flat=[0,1,2].map(function(n){return [fx[n],fy[n],ft[n]]})}
      var pr=function(a,l){return [g/as*a[0]-ox*a[2],g*a[1]-oy*a[2],-a[2]-(l?.2:0),-a[2]]};
      if(leaves){var x=pr(X),y=pr(Y),o=pr(T,1),c=[0,1,3].map(function(n){return [x[n]*3.2/1280,-y[n]*2/800,o[n]-1.6*x[n]+y[n]]}),m=[];
        for(var n=0;n<3;n++)m.push([w/2*(c[0][n]+c[2][n]),h/2*(c[2][n]-c[1][n]),0,c[2][n]]);
        leaves[i].style.transform="matrix3d("+[].concat(m[0],m[1],[0,0,1,0],m[2]).map(function(q){return q.toFixed(9)})+")";continue}
      gl.uniformMatrix4fv(U.m,false,new Float32Array([].concat(pr(X),pr(Y),pr(Z),pr(T,1))));gl.uniform2f(U.r,S[i][1],S[i][2]);gl.bindTexture(gl.TEXTURE_2D,S[i][0]);gl.uniform1f(U.a,v[4]);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
    }
    var n=Math.round(s);if(n!==step){step=n;parts.forEach(function(p,i){p.classList.toggle("now",i===n)});rungs.forEach(function(b,i){b.setAttribute("aria-current",i===n)});if(small)rungs[n].parentNode.scrollTo({left:rungs[n].offsetLeft-60});turns=performance.now();held=0;choose(0);var v=$("#onfile");n===M?play(v):v.pause()}mark(s)}
  function run(){if(!lit)return;paint5();requestAnimationFrame(run)}
  new IntersectionObserver(function(l){var on=l[0].isIntersecting;if(on&&!lit){lit=true;play(reel5);run()}else if(!on){lit=false;reel5.pause();$("#onfile").pause()}}).observe(hall);
  rungs.forEach(function(b,i){b.onclick=function(){scrollTo({top:hall.offsetTop+(hall.offsetHeight-innerHeight)*(i+.25)/(M+1),behavior:still?"auto":"smooth"})}});addEventListener("resize",paint5);paint5()}
new IntersectionObserver(function(l,o){if(l[0].isIntersecting){o.disconnect();atlas()}},{rootMargin:"80%"}).observe(hall);

/* one van in six files */
var slips=window.SLIPS||[],names=all(".names button"),van=$(".van"),page=0,mine6=false,near6=false;
function slip(k){page=k;var s=slips[k],few=s[1].some(function(l){return !l[1]});names.forEach(function(b,i){b.setAttribute("aria-pressed",i===k)});$("#slip-path").textContent=s[0];var o=$("#slip");o.textContent="";s[1].forEach(function(l){var e=document.createElement("span");e.textContent=l[0];if(l[1])e.className=few?"hit one":"hit";o.appendChild(e)});o.scrollTop=0;van.className="van "+(s[2]?"is3":"is2")}
function fit(){var i=$("img",van),v=$("svg",van),w=van.clientWidth,h=i.clientHeight,z=Math.max(w/840,h/630);v.style.cssText="width:"+840*z+"px;height:"+630*z+"px;left:"+(w-840*z)*.78+"px;top:"+(h-630*z)*.5+"px"}
if(slips.length){names.forEach(function(b,k){b.onclick=function(){mine6=true;slip(k)}});slip(0);fit();addEventListener("resize",fit);$("img",van).addEventListener("load",fit);new IntersectionObserver(function(l){near6=l[0].isIntersecting;fit()},{threshold:.4}).observe($(".written"));if(!still)setInterval(function(){if(near6&&!mine6&&!document.hidden)slip((page+1)%slips.length)},3200)}

/* the days nobody wants to record: the film, and under it what the car wrote down. Where a film stands still (swing), the recording waits */
var days=window.MOMENTS||{},scr=$(".view"),calls=all(".calls button"),tr=$("#trace"),onair=false,hold=false,FPS=24,ahead=null;
function clip(){return $(".now",scr)}
function when(v,m){var f=v.currentTime*FPS,s=m.swing||0;return f<m.pre?f:f<m.pre+s?m.pre:Math.min(m.rows.length-1,f-s)}
function call(n){var a=clip(),b=$('[data-case="'+n+'"]',scr);if(a===b){b.currentTime=0;play(b);return}all("video",scr).forEach(function(v){v.classList.remove("was","in")});a.classList.remove("now");a.classList.add("was");b.classList.add("now","in");a.pause();if(b.currentTime)b.currentTime=0;if(onair)play(b);calls.forEach(function(c){c.setAttribute("aria-pressed",c.dataset.case===n)});if(small){var c=$('.calls [aria-pressed=true]');c.parentNode.scrollTo({left:c.offsetLeft-20,behavior:still?"auto":"smooth"})}warm()}
function warm(){var k=calls.findIndex(function(c){return c.getAttribute("aria-pressed")==="true"}),v=$('[data-case="'+calls[(k+1)%calls.length].dataset.case+'"]',scr);if(!v.getAttribute("src")){v.preload="auto";v.src=reel(v.dataset.film)}}   // the next one is ready before it is asked for
calls.forEach(function(c){c.onclick=function(){call(c.dataset.case)};c.addEventListener("pointerenter",function(){var v=$('[data-case="'+c.dataset.case+'"]',scr);if(!v.getAttribute("src")){v.preload="auto";v.src=reel(v.dataset.film)}})});
all("video",scr).forEach(function(v,k){v.onended=function(){if(!hold)call(calls[(k+1)%calls.length].dataset.case)}});
function chart(){var v=clip(),m=days[v.dataset.case];if(!m)return;var d=Math.min(devicePixelRatio||1,2),W=tr.clientWidth,H=tr.clientHeight,c=tr.getContext("2d");if(tr.width!==Math.round(W*d)||tr.height!==Math.round(H*d)){tr.width=Math.round(W*d);tr.height=Math.round(H*d)}c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,W,H);
  var n=m.rows.length-1,t=when(v,m),i=Math.floor(t),r=m.rows[i],top=[60,12],x=function(k){return 8+k/n*(W-16)},y=function(q,s){return H-12-Math.min(1,q/top[s])*(H-26)},s,k;
  c.fillStyle="#2c323a";c.fillRect(8,H-12,W-16,1);c.lineJoin="round";c.lineWidth=2.5;
  for(s=1;s>=0;s--)[0,1].forEach(function(past){c.beginPath();for(k=past?0:i;k<=(past?i:n);k++)c.lineTo(x(k),y(m.rows[k][s],s));if(past)c.lineTo(x(t),y(m.rows[i][s],s));c.strokeStyle=(s?"rgba(255,255,255,":"rgba(255,184,28,")+(past?1:.3)+")";c.stroke()});
  c.fillStyle="rgba(255,255,255,.5)";c.fillRect(x(m.pre)-.5,8,1,H-20);c.fillStyle="#fff";c.fillRect(x(t)-1,4,2,H-16);
  $("#kmh").textContent=Math.round(r[0]);$("#near").textContent=r[1]<10?r[1].toFixed(1):Math.round(r[1]);tr.setAttribute("aria-valuenow",Math.round(t/n*100));tr.setAttribute("aria-valuetext",Math.round(r[0])+" km/h, "+r[1]+" m to the nearest road user")}
function tick(){if(!onair)return;chart();requestAnimationFrame(tick)}
function seek(q){var v=clip(),m=days[v.dataset.case];if(!m||!v.duration)return;var k=Math.max(0,Math.min(1,q))*(m.rows.length-1),t=(k<=m.pre?k:k+(m.swing||0))/FPS;ahead=Math.min(v.duration-.05,t);if(!v.seeking){v.currentTime=ahead;ahead=null}v.onseeked=function(){if(ahead!==null){v.currentTime=ahead;ahead=null}}}
function put(e){var r=tr.getBoundingClientRect();seek((e.clientX-r.left-8)/(r.width-16))}
tr.onpointerdown=function(e){hold=true;clip().pause();tr.setPointerCapture(e.pointerId);put(e)};tr.onpointermove=function(e){if(hold)put(e)};tr.onpointerup=tr.onpointercancel=function(){if(!hold)return;hold=false;play(clip())};
tr.onkeydown=function(e){var g={ArrowLeft:-.02,ArrowRight:.02}[e.key];if(g){e.preventDefault();seek(tr.getAttribute("aria-valuenow")/100+g)}};
new IntersectionObserver(function(l){var on=l[0].isIntersecting;if(on&&!onair){onair=true;play(clip());warm();tick()}else if(!on){onair=false;clip().pause()}},{threshold:.2}).observe(scr);addEventListener("resize",chart);chart();

/* labels against the picture they belong to */
var look=$("#lookat");if(look){$("input",look).oninput=function(){look.style.setProperty("--x",this.value+"%")};$(".which").addEventListener("pointerenter",function(){all(".which button").forEach(function(b){new Image().src="assets/img/"+b.dataset.img+".webp"})},{once:true});all(".which button").forEach(function(b){b.onclick=function(){all(".which button").forEach(function(o){o.setAttribute("aria-pressed",o===b)});var i=$("#over");i.src="assets/img/"+b.dataset.img+".webp";i.alt="The same moment with "+b.dataset.alt}})}

/* sixty-four drives in one film, cut into tiles. A request moves the sixteen that answer it until they fill the wall, the others fold away.
   It is all drawn from the film that is already running, so an answer shows in the next frame. */
(function(){
var c=$("#wall"),x=c.getContext("2d"),v=$("#worlds"),lines=all(".asks li"),tags={"rain":[3,5,9,11,13,27,28,30,37,39,42,44,48,49,51,56],"night":[4,8,10,12,16,19,23,32,38,40,41,45,55,57,58,63],"country":[2,6,15,16,25,29,34,43,44,48,51,53,54,55,56,59],"trouble":[1,7,11,17,28,32,36,37,39,40,45,46,50,52,58,61]},first=new Image(),on=false,mine=false,asked="all",t0=-1e9,LONG=750,cut,W=0,H=0;
tags.all=[];for(var i=0;i<64;i++)tags.all.push(i);first.src=v.poster;
function goal(name){var g=tags[name],n=Math.sqrt(g.length),o=[];for(var i=0;i<64;i++){var k=g.indexOf(i);if(k>=0)o.push([k%n/n,Math.floor(k/n)/n,1/n,1]);else o.push([(i%8+.5)/8,(Math.floor(i/8)+.5)/8,0,0])}return o}
var from=goal("all"),to=goal("all"),at=goal("all");
function size(){var r=c.getBoundingClientRect(),d=Math.min(2,devicePixelRatio||1);W=c.width=Math.round(r.width*d);H=c.height=Math.round(r.height*d);draw()}
function draw(){var p=still?1:Math.min(1,(performance.now()-t0)/LONG),src=v.readyState>1?v:first,sw=src.videoWidth||src.naturalWidth,sh=src.videoHeight||src.naturalHeight;if(!sw||!W)return;
  sw/=8;sh/=8;x.clearRect(0,0,W,H);
  for(var pass=0;pass<2;pass++)for(var i=0;i<64;i++){if(to[i][3]!==pass)continue;
    var q=Math.max(0,Math.min(1,(p*1.35-.35*((i*37%64)/64))));q=1-Math.pow(1-q,4);var a=at[i];for(var j=0;j<3;j++)a[j]=from[i][j]+(to[i][j]-from[i][j])*q;
    if(a[2]<.002)continue;var l=Math.round(a[0]*W),u=Math.round(a[1]*H),w=Math.round((a[0]+a[2])*W)-l,h=Math.round((a[1]+a[2])*H)-u,z=Math.min(sw/w,sh/h),cw=w*z-2,ch=h*z-2;
    x.drawImage(src,i%8*sw+(sw-cw)/2,Math.floor(i/8)*sh+(sh-ch),cw,ch-1,l,u,w,h)}}
function ask(name){if(name===asked)return;asked=name;from=at.map(function(a){return a.slice()});to=goal(name);t0=performance.now();lines.forEach(function(l){var b=$("button",l),y=b.dataset.ask===name;l.classList.toggle("now",y);b.setAttribute("aria-pressed",y)});if(!on)draw()}
function turnOn(){if(!on)return;draw();requestAnimationFrame(turnOn)}
lines.forEach(function(l){var b=$("button",l);b.onpointerdown=b.onclick=function(){mine=true;ask(b.dataset.ask)};l.addEventListener("focusin",function(){mine=true})});
new IntersectionObserver(function(l){var s=l[0].isIntersecting;if(s&&!on){on=true;play(v);cut=setInterval(function(){if(mine||still)return clearInterval(cut);var k=lines.findIndex(function(l){return l.classList.contains("now")});ask($("button",lines[(k+1)%lines.length]).dataset.ask)},4200);turnOn()}else if(!s&&on){on=false;clearInterval(cut);v.pause()}},{threshold:.15}).observe(c);
new IntersectionObserver(function(l,o){if(l[0].isIntersecting){o.disconnect();if(!v.getAttribute("src")){v.preload="auto";v.src=reel("wall")}}},{rootMargin:"120%"}).observe(c);
first.onload=draw;addEventListener("resize",size);size();
})();
})();
