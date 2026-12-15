// Usage: <div class="stepper" data-text="aaabdaaabac" data-merges="3"></div>
// Mirrors minitok get_stats/merge/BasicTokenizer.train. The user guesses the pair, then reveals it.
document.querySelectorAll('.stepper').forEach(el=>{
  const text=el.dataset.text,max=+el.dataset.merges;
  const name=(i,v)=>i<256?`${i} ${String.fromCharCode(i)}`:`${i} "${v[i]}"`;
  let ids,vocab,n,last;
  el.innerHTML='<div class="toks"></div><button>Reveal next merge</button><button>Reset</button><div class="info"></div>';
  const [toks,next,reset,info]=el.children;
  const draw=()=>{toks.innerHTML='';ids.forEach(i=>{const s=document.createElement('span');s.textContent=name(i,vocab);if(i===last)s.className='new';toks.appendChild(s);});next.disabled=n>=max;};
  const init=()=>{ids=[...new TextEncoder().encode(text)];vocab={};ids.forEach(i=>vocab[i]=String.fromCharCode(i));n=0;last=null;info.textContent='Guess the pair that merges first, then reveal.';draw();};
  next.onclick=()=>{
    const c=new Map();for(let i=0;i+1<ids.length;i++){const k=ids[i]+','+ids[i+1];c.set(k,(c.get(k)||0)+1);}
    let best,bc=0;for(const [k,v] of c)if(v>bc){best=k;bc=v;}   // first seen wins a tie, like Python max()
    const [a,b]=best.split(',').map(Number),id=256+n,out=[];
    for(let i=0;i<ids.length;i++){if(i+1<ids.length&&ids[i]===a&&ids[i+1]===b){out.push(id);i++;}else out.push(ids[i]);}
    const tied=[...c.values()].filter(v=>v===bc).length;
    vocab[id]=vocab[a]+vocab[b];ids=out;n++;last=id;
    info.textContent=`Merge ${n}: (${a}, ${b}) -> ${id} = "${vocab[id]}", counted ${bc} times`+(tied>1?` (${tied}-way tie: first seen wins)`:'')+`. Length is now ${ids.length}.`;
    draw();
  };
  reset.onclick=init;init();
});
