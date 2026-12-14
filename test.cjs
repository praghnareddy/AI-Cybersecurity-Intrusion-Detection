const assert=require('assert'),cache={},inputs=[];
class Element{append(...a){if(a[0]?.type==='number')inputs.push(a[0])} add(){} replaceChildren(){inputs.length=0} get valueAsNumber(){return +this.value}}
const document={getElementById:id=>cache[id]??=new Element(),createElement:()=>new Element(),createTextNode:x=>x,querySelectorAll:()=>inputs},Option=Element;
eval(require('fs').readFileSync('FlowLab.html','utf8').split('<script>')[1].split('</script>')[0]+`
assert(d.samples.every(s=>Math.abs(score(s.x)-s.p)<1e-6))
run(5);assert.equal(log[0][6],'Escalate');assert.equal(log[2][6],'Simulated block');resetLog();assert(!log.length);console.log(d.samples.length,'scores and response tests passed')`)
