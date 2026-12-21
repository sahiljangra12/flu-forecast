/* Accessibility helpers added by the Dec 2026 audit: name unlabeled controls, give named non-interactive elements a role, and keep hidden panels out of keyboard reach. */
(function(){
  var F='a[href],button,input,select,textarea,[tabindex]:not([tabindex="-1"])';
  function rgb(c){var m=c.match(/[\d.]+/g);return m?m.map(Number):null}
  function lum(c){var f=function(v){v/=255;return v<=0.03928?v/12.92:Math.pow((v+0.055)/1.055,2.4)};return 0.2126*f(c[0])+0.7152*f(c[1])+0.0722*f(c[2])}
  function cr(a,b){var x=lum(a),y=lum(b);return (Math.max(x,y)+0.05)/(Math.min(x,y)+0.05)}
  function bgOf(el){for(var e=el,i=0;e&&e.nodeType===1;e=e.parentElement,i++){var cs=getComputedStyle(e);if(cs.backgroundImage&&cs.backgroundImage!=='none'&&!/gradient/.test(cs.backgroundImage))return null;var c=rgb(cs.backgroundColor);if(c&&(c.length<4||c[3]>0.95)){if(i<3&&e.style&&e.style.background)return null;return c}}return [255,255,255]}
  function nudge(){var n=0;document.querySelectorAll('body *').forEach(function(el){if(n>600)return;if(el.closest('svg,[title],canvas,video,.leaflet-container,.maplibregl-map'))return;
    if(![].some.call(el.childNodes,function(t){return t.nodeType===3&&t.textContent.trim().length>1}))return;var r=el.getBoundingClientRect();if(!r.width||!r.height)return;n++;
    var cs=getComputedStyle(el),fg=rgb(cs.color);if(!fg||(fg[3]!==undefined&&fg[3]<1))return;var bg=bgOf(el);if(!bg)return;var size=parseFloat(cs.fontSize),bold=parseInt(cs.fontWeight)>=700;
    var need=(size>=24||(bold&&size>=18.66))?3.05:4.55;if(cr(fg,bg)>=need)return;var dark=lum(bg)>0.4,c=fg.slice(0,3);
    for(var k=0;k<40&&cr(c,bg)<need;k++)c=c.map(function(v){return dark?Math.max(0,v*0.94):Math.min(255,v+(255-v)*0.08)});
    el.style.setProperty('color','rgb('+c.map(Math.round).join(',')+')','important')});}
  function txt(e){return (e||{}).textContent?e.textContent.replace(/\s+/g,' ').trim().slice(0,80):''}
  function fix(root){
    root.querySelectorAll('input:not([type=hidden]),select,textarea').forEach(function(el){
      if(el.getAttribute('aria-label')||el.getAttribute('aria-labelledby')||(el.id&&document.querySelector('label[for="'+el.id+'"]'))||el.closest('label'))return;
      var n=el.getAttribute('title')||el.getAttribute('placeholder')||txt(el.previousElementSibling)||txt(el.parentElement&&el.parentElement.querySelector('label,span,b,small'))||el.id.replace(/[-_]/g,' ');
      if(n)el.setAttribute('aria-label',n);
    });
    root.querySelectorAll('div[aria-label],span[aria-label],path[aria-label],g[aria-label],circle[aria-label]').forEach(function(el){
      if(!el.getAttribute('role'))el.setAttribute('role',el.querySelector(F)?'group':el.hasAttribute('tabindex')?'button':'img');
    });
    root.querySelectorAll('[role=img]').forEach(function(el){if(el.querySelector(F))el.setAttribute('role','group')});
    root.querySelectorAll('summary a,summary button').forEach(function(a){var d=a.closest('details'),sm=a.closest('summary');if(d&&sm&&!a.dataset.moved){a.dataset.moved='1';d.parentNode.insertBefore(a,d.nextSibling);a.style.margin='8px 0 14px';a.style.display='inline-flex'}});
    document.querySelectorAll('body *').forEach(function(el){if(el.children.length>40)return;var cs=getComputedStyle(el);if(!/(auto|scroll)/.test(cs.overflowX+cs.overflowY))return;if((el.scrollWidth>el.clientWidth+2||el.scrollHeight>el.clientHeight+2)&&!el.hasAttribute('tabindex')&&!el.querySelector(F)){el.setAttribute('tabindex','0');if(!el.getAttribute('aria-label')&&!el.getAttribute('role'))el.setAttribute('role','region'),el.setAttribute('aria-label','Scrollable content')}});
    nudge();
    root.querySelectorAll('svg[role=img]').forEach(function(s){
      if(s.getAttribute('aria-label')||s.getAttribute('aria-labelledby')||s.querySelector('title'))return;
      var h=s.closest('figure,section,div');var t=h&&h.querySelector('figcaption,h2,h3,h4');s.setAttribute('aria-label',t?txt(t):'Chart');
    });
    root.querySelectorAll('[role=tooltip]').forEach(function(t){if(!txt(t))t.setAttribute('aria-hidden','true');else t.removeAttribute('aria-hidden')});
    root.querySelectorAll('[aria-hidden=true]').forEach(function(el){if(el.querySelector('a,button,input,select,textarea,[tabindex]'))el.setAttribute('inert','');});
    root.querySelectorAll('[inert]:not([aria-hidden=true])').forEach(function(el){if(el.dataset.a11yInert!=='keep')el.removeAttribute('inert')});
  }
  var q=0;function run(){q=0;try{fix(document)}catch(e){}}
  function later(){if(!q)q=setTimeout(run,250)}
  if(document.readyState!=='loading')run();else document.addEventListener('DOMContentLoaded',run);
  addEventListener('load',run);
  try{new MutationObserver(later).observe(document.documentElement,{subtree:true,childList:true,attributes:true,attributeFilter:['aria-hidden']})}catch(e){}
})();
