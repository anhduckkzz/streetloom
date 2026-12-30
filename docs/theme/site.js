(function(){
var $=function(s,r){return (r||document).querySelector(s)},all=function(s,r){return Array.prototype.slice.call((r||document).querySelectorAll(s))},root=document.documentElement;
all(".theme").forEach(function(b){b.onclick=function(){root.dataset.theme=root.dataset.theme==="dark"?"light":"dark";try{localStorage.theme=root.dataset.theme}catch(e){}}});
function copied(b,t){var was=b.textContent;function done(w){b.textContent=w;setTimeout(function(){b.textContent=was},1500)}
  if(navigator.clipboard)navigator.clipboard.writeText(t).then(function(){done("Copied")},function(){done("Press Ctrl C")});else{var a=document.createElement("textarea");a.value=t;document.body.appendChild(a);a.select();var ok=document.execCommand("copy");a.remove();done(ok?"Copied":"Press Ctrl C")}}
all(".copy").forEach(function(b){b.onclick=function(){copied(b,$("pre",b.parentNode).textContent.replace(/^\$ /gm,""))}});
all(".copy-page").forEach(function(b){b.onclick=function(){fetch(b.dataset.md).then(function(r){if(!r.ok)throw 0;return r.text()}).catch(function(){return $("h1").textContent+"\n\n"+$("article").innerText}).then(function(t){copied(b,t)})}});
all("[role=tablist]").forEach(function(l){var t=all("[role=tab]",l);function pick(i,move){t.forEach(function(b,k){var on=k===i;b.setAttribute("aria-selected",on);b.tabIndex=on?0:-1;document.getElementById(b.getAttribute("aria-controls")).hidden=!on});if(move)t[i].focus()}
  t.forEach(function(b,i){b.onclick=function(){pick(i);
      if(l.closest(".tabs"))all(".tabs [role=tab]").forEach(function(o){if(o!==b&&o.textContent===b.textContent&&o.getAttribute("aria-selected")!=="true")o.click()})};   // the same choice everywhere on the page
    b.onkeydown=function(e){var d={ArrowRight:1,ArrowDown:1,ArrowLeft:-1,ArrowUp:-1}[e.key];if(d){e.preventDefault();pick((i+d+t.length)%t.length,true)}}})});
var menu=$(".menu"),side=$(".side");if(menu)menu.onclick=function(){menu.setAttribute("aria-expanded",side.classList.toggle("open"))};
if(side){var now=$("[aria-current]",side);if(now)side.scrollTop=now.offsetTop-side.clientHeight/2}
var links=all(".toc a");if(links.length){var spots=links.map(function(a){return document.getElementById(decodeURIComponent(a.hash.slice(1)))});var mark=function(){var k=0;spots.forEach(function(s,i){if(s&&s.getBoundingClientRect().top<140)k=i});if(innerHeight+scrollY>=document.body.scrollHeight-4)k=links.length-1;links.forEach(function(a,i){a.classList.toggle("on",i===k)})};addEventListener("scroll",mark,{passive:true});mark()}
/* search */
var box=$("dialog.search");if(box){var inp=$("input",box),hits=$("#hits"),at=0;
  var esc=function(t){return t.replace(/[&<>"]/g,function(c){return "&#"+c.charCodeAt(0)+";"})};
  function draw(){var q=inp.value.toLowerCase().trim().split(/\s+/).filter(Boolean),r=[];
    if(q.length)(window.SEARCH||[]).forEach(function(e){var t=e[1].toLowerCase(),h=e[2].toLowerCase(),b=e[3].toLowerCase(),s=0;for(var i=0;i<q.length;i++){var w=q[i],p=(h===w?60:0)+(h.indexOf(w)===0?24:h.indexOf(w)>=0?14:0)+(t.indexOf(w)>=0?(h?5:20):0)+(b.indexOf(w)>=0?3:0);if(!p)return;s+=p}r.push([s,e])});
    r.sort(function(a,b){return b[0]-a[0]});at=0;var re=q.length?new RegExp("("+q.map(function(w){return w.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")}).join("|")+")","gi"):null,m=function(t){return esc(t).replace(re,"<mark>$1</mark>")};
    hits.innerHTML=r.slice(0,24).map(function(x){var e=x[1],i=Math.max(0,e[3].toLowerCase().indexOf(q[0])-40);return '<li><a href="'+e[0]+'">'+m(e[2]||e[1])+(e[2]?" <small>"+esc(e[1])+"</small>":"")+"<small>"+m(e[3].slice(i,i+130))+"</small></a></li>"}).join("")||(q.length?"<li><p>Nothing found. Try one word, such as camera, map or token.</p></li>":"<li><p>Type what you are looking for: a setting, a function or a topic.</p></li>");sel(0)}
  function sel(d){var a=all("a",hits);if(!a.length)return;at=(at+d+a.length)%a.length;a.forEach(function(x,i){x.classList.toggle("on",i===at)});if(d)a[at].scrollIntoView({block:"nearest"})}
  var open=function(){if(!box.open){box.showModal();inp.select();draw()}};all("[data-search]").forEach(function(b){b.onclick=open});inp.oninput=draw;
  inp.onkeydown=function(e){if(e.key==="ArrowDown"||e.key==="ArrowUp"){e.preventDefault();sel(e.key==="ArrowDown"?1:-1)}if(e.key==="Enter"){var a=all("a",hits)[at];if(a){box.close();a.click()}}};hits.onclick=function(){box.close()};
  box.onclick=function(e){if(e.target===box)box.close()};addEventListener("keydown",function(e){if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="k"||e.key==="/"&&!/input|textarea/i.test(document.activeElement.tagName)){e.preventDefault();open()}});if(/Mac/.test(navigator.platform))all(".find kbd").forEach(function(k){k.textContent="⌘ K"})}
})();
