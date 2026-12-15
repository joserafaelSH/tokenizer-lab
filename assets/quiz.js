// Usage: <div class="quiz" data-q="Question?" data-correct="1" data-explain="Why."
//          data-options='["a","b","c"]'></div>   then include this script.
document.querySelectorAll('.quiz').forEach(el=>{
  const opts=JSON.parse(el.dataset.options),right=+el.dataset.correct;
  el.innerHTML='<p></p>';el.firstChild.textContent=el.dataset.q;
  const fb=document.createElement('div');fb.className='fb';
  opts.forEach((t,i)=>{
    const b=document.createElement('button');b.textContent=t;
    b.onclick=()=>{
      if(i===right){b.className='right';el.querySelectorAll('button').forEach(x=>x.disabled=true);
        fb.textContent='Correct. '+el.dataset.explain;}
      else{b.className='wrong';b.disabled=true;fb.textContent='Not quite. Try another, then read the explanation after you get it.';}
    };el.appendChild(b);
  });el.appendChild(fb);
});
