// Usage: <div class="stepper encode" data-merges='[["a","b"],["b","c"]]' data-text="abcbc"></div>
// Merges are given as strings, in learned order. Mirrors BasicTokenizer.encode.
document.querySelectorAll('.stepper.encode').forEach(el=>{
  const merges=JSON.parse(el.dataset.merges);
  el.innerHTML='<div class="info"></div><div class="toks"></div><button>Apply next merge</button><button>Reset</button><div class="info"></div>';
  const [rules,toks,next,reset,info]=el.children;
  rules.textContent='Merge table: '+merges.map(([a,b],i)=>`${i+1}. ${a}+${b}`).join('   ');
  let parts,last;
  const rank=(a,b)=>{const i=merges.findIndex(m=>m[0]===a&&m[1]===b);return i<0?Infinity:i;};
  const best=()=>{let r=Infinity;for(let i=0;i+1<parts.length;i++)r=Math.min(r,rank(parts[i],parts[i+1]));return r;};
  const draw=()=>{toks.innerHTML='';parts.forEach(p=>{const s=document.createElement('span');s.textContent=p;if(p===last)s.className='new';toks.appendChild(s);});next.disabled=best()===Infinity;
    if(next.disabled)info.textContent+=' No pair is in the table: done.';};
  next.onclick=()=>{
    const r=best(),[a,b]=merges[r],out=[];
    for(let i=0;i<parts.length;i++){if(parts[i]===a&&parts[i+1]===b){out.push(a+b);i++;}else out.push(parts[i]);}
    parts=out;last=a+b;info.textContent=`Applied merge ${r+1} (${a}+${b}), the earliest one present.`;draw();
  };
  reset.onclick=()=>{parts=[...el.dataset.text];last=null;info.textContent='Predict which merge applies first.';draw();};
  reset.onclick();
});
