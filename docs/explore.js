'use strict';
const $ = id => document.getElementById(id);
const repo = 'https://github.com/marbinner/nnmem/blob/main/';
const palette = ['#64efd0','#b49aff'];
const pretty = v => Number.isFinite(v) ? v.toLocaleString('en-US',{maximumFractionDigits:3}) : 'Never';
const compact = n => n>=1e6 ? (n/1e6).toFixed(1)+'M' : n>=1e4 ? (n/1e3).toFixed(1)+'k' : pretty(+n.toFixed(2));
const option = (name, label, values, initial) => ({name, label, values, initial});
const slider = (name, label, min, max, initial, step=.01) => ({name, label, min, max, initial, step});
const lr = slider('lr','Learning rate η',.01,.99,.05);
const steps = c => c === 1 ? Infinity : c === 0 ? 1 : Math.ceil(Math.log(.05)/(2*Math.log(c)));
const labels = option('labels','Training labels',['True parity','Shuffled'],1);

const baseNames=['Cyclic','Dihedral','Permuted','Left','Right','Constant'];
const densityLevels=[0.1,0.25,0.4,0.5,0.6,0.75,1,1.5,2,3];
const selector=(name,label,marks,initial)=>({...slider(name,label,0,marks.length-1,initial,1),marks});
const probability=x=>(100*x).toFixed(2)+'%';

// Each row is the x value followed by the two plotted values.
const studies = [
  {
    id:'bit', title:'One bit', report:'studies/00-one-bit.md',
    inputs:[lr,slider('noise','Observation noise σ',0,.5,.10)],
    method:'One scalar starts at zero. The target is a single fair sign. Curves show the exact squared error and the probability of incorrectly decoding the sign from a Gaussian-noisy observation of the parameter. Noise is added only at readout. The normal CDF is evaluated numerically.',
    compute({lr,noise}) {
      const t = steps(1-lr);
      const rows = Array.from({length:Math.ceil(t*1.5)+1},(_,i)=>{
        const residual = (1-lr)**i;
        return [i, residual**2, i===0 ? .5 : noise===0 ? 0 : tail((1-residual)/noise)];
      });
      return {rows, title:'Error over training', names:['Squared error','Bit error probability'], axis:'Gradient steps',
        stats:[['1','Step to encode sign'],[pretty(t),'Steps to MSE ≤ 0.05']],
        text:`The exact parameter reveals the sign on step one. With σ = ${noise.toFixed(2)}, the optimal decoder misreads ${(100*rows[1][2]).toFixed(1)}% of first-step observations. Noise changes what the observer can recover without changing the training trajectory.`};
    }
  },
{
    id:'scalar', title:'Scalar memory', report:'studies/00b-scalar-code.md',
    inputs:[slider('bits','Independent labels k',1,12,8,1),slider('sigma','Observation noise σ',0,.10,.01,.001)],
    method:'Use k independent fair signs as labels on k positive inputs proportional to powers of two. Normalize the input vector to unit length. One gradient step from zero with learning rate 1 on half the sum of squared errors gives the optimal scalar weight. The chart compares its expected MSE with the probability of decoding at least one bit incorrectly from that weight after adding Gaussian observation noise. For 2ᵏ equally spaced weights, the latter is twice the one-sided tail probability beyond half a gap, multiplied by 1 − 2⁻ᵏ to account for the two endpoints.',
    file:'scalar_code.csv',
    compute({bits,sigma}) {
      const rows=Array.from({length:12},(_,i)=>{
        const k=i+1, radius=Math.sqrt(3/(4**k-1));
        return [k, 1-1/k, sigma===0 ? 0 : 2*(1-2**(-k))*tail(radius/sigma), radius];
      });
      const [k,mse,error,radius]=rows[bits-1];
      return {rows, title:'One scalar after one step', names:['Best MSE','Decoding error'], axis:'Independent labels',
        discrete:true, unitScale:true, point:bits-1, pointKey:'bits',
        stats:[[pretty(2**k),'Distinct weights'],[radius.toFixed(6),'Decoding radius']],
        text:`All ${k} ${k===1?'bit fits':'bits fit'} in the exact weight. A decoder with noise σ = ${sigma.toFixed(3)} misreads at least one bit ${(100*error).toFixed(1)}% of the time. The linear predictor itself has expected training MSE ${mse.toFixed(3)}.`};
    }
  },
  {
    id:'pairs', title:'Input similarity', report:'studies/01-two-inputs.md',
    inputs:[slider('rho','Input similarity ρ',0,1,.80),lr,option('relation','Label relationship',['Matching','Opposite'],1)],
    method:'Analytic curves for two unit vectors with cosine similarity ρ. A fair random sign determines the first label. The second copies or flips it. From zero, full-batch gradient descent minimizes half the sum of squared errors. Each update multiplies the residual by 1 − η(1 ± ρᵖ). Linear features use p = 1 and quadratic features use p = 2. The independent numerical sweep checks a discrete subset of the slider settings.',
    file:'exact_pairs.csv',
    compute({rho,lr,relation}) {
      const factors = [1,2].map(p=>Math.abs(1 - lr*(1 + (relation ? -1 : 1)*rho**p)));
      const [a,b] = factors.map(steps);
      const end = isFinite(a) ? Math.max(5,Math.ceil(a*1.22),Math.ceil(b*1.22)) : 100;
      const rows = Array.from({length:end+1},(_,t)=>[t, ...factors.map(f=>f**(2*t))]);
      let text;
      if (!isFinite(a)) text = 'Identical inputs carry conflicting labels. Both models remain at zero output, so neither can reach the target.';
      else if (a === b) text = 'Both models first reach the target on the same update. Try changing the label relationship, similarity or learning rate.';
      else text = `${a < b ? 'Linear' : 'Quadratic'} features reach the loss target in ${pretty(Math.abs(a-b))} fewer ${Math.abs(a-b)===1 ? 'step' : 'steps'}. ${relation ? 'Squaring the similarity makes it easier to separate the two opposing targets.' : a < b ? 'The shared target benefits from greater similarity in the linear representation.' : 'The larger linear update overshoots the target. Quadratic features now converge faster.'}`;
      return {rows, title:'Mean squared error', names:['Linear','Quadratic'], axis:'Gradient steps', threshold:true,
        stats:[[pretty(a),'Linear steps'],[pretty(b),'Quadratic steps']], text};
    }
  },
  {
    id:'symmetry', title:'Sign symmetry', report:'studies/02-sign-symmetry.md',
    inputs:[option('activation','Activation',['ReLU','Tanh','Tanh + bias'],0),
            option('point','Inspect original similarity',['0','0.9','0.99'],2)],
    method:'We flipped one input and its label in each of 32 pairs, preserving the joint second moments. A 128-unit network trained both layers from matched starts. The chart compares median steps to MSE ≤ 0.05 at three discrete settings. The speed ratio is the median of 21 within-seed ratios. The fixed tanh bias is +0.5.',
    file:'symmetry.csv',
    compute({activation,point}) {
      const rows = research.flips[['relu','tanh','shifted_tanh'][activation]];
      const [rho, a, b, ratio, wins] = rows[point];
      return {rows,title:'Median steps to target',names:['Original','Flipped'],axis:'Original pair cosine · discrete settings',discrete:true,point,
        stats:[[ratio.toFixed(2)+'×','Paired speed ratio'],[wins+'/21','Flipped faster']],
        text:`At cosine ${rho}, the median was ${a} steps before the flip and ${b} after it. ${activation===1 ? 'The two series overlap exactly. Bias-free tanh is odd, so every update is invariant.' : 'The sign flip preserves all input singular values. This speed ratio is empirical and depends on the activation.'}`};
    }
  },
{
    id:'gap',code:'03',title:'Shrinking bias',report:'studies/03-numerics.md',
    inputs:[option('power','Bias exponent γ',['0.25','0.5','0.75','1','1.25'],2),
            slider('gapPower','Gap exponent j',6,30,30,4)],
    method:'For δ = 2⁻ʲ and fixed hidden bias δᵞ, task A uses nearby inputs with opposing labels. Task B flips one input together with its label. Each point shows the median of 24 paired speed ratios from three network widths and eight mirrored starts. Flow trains both layers. Frozen uses only the gradients at initialization. Each vertical grid step multiplies the ratio by the same factor.',
    file:'shrinking_flow.csv',
    compute({power,gapPower}){
      const rows=research.gaps[['0.25','0.5','0.75','1.0','1.25'][power]];
      const point=(gapPower-6)/4;
      const [j,a,b]=rows[point];
      const limit=['The nonlinear ratio grows without bound.','The ratio grows only logarithmically in the inverse gap.','The limiting flow ratio is 2×, even as the frozen ratio grows without bound.','Both limiting flow times agree to leading order.','Both models predict a limiting ratio of 1×.'][power];
      return {rows,title:'Time in A divided by time in B',names:['Flow','Frozen'],axis:'Gap exponent j · log vertical scale',
        discrete:true,log:true,point,pointKey:'gapPower',
        stats:[[compact(a)+'×','Flow ratio'],[compact(b)+'×','Frozen ratio']],
        text:`At j = ${j}, a larger ratio means a greater advantage for the flipped task. ${limit} The calculation uses symmetric tanh networks with zero initial readout.`};
    }
  },
  {
    id:'stability',code:'03b',title:'Stability',report:'studies/03-stability.md',
    inputs:[option('mode','Reduction order',['Tree','Serial','Tree + offset'],1),
            option('flag','Outcome',['Large deviation','Timeout'],0),
            option('point','Inspect gap exponent j',['7','9','11'],2)],
    method:'Each rate is a multiple of the predicted stability threshold at the symmetric target crossing. We used 24 runs at each gap and rate, covering eight starts and three tasks. A large deviation means the output orthogonal to the label pattern exceeded 0.01 in magnitude. A timeout means the training error target was missed by twice the flow time, rounded up to whole steps. The perturbed tree adds 10⁻¹⁰ to one initial weight.',
    file:'transverse_gd.csv',
    compute({mode,flag,point}){
      const key=['tree','serial','perturbed'][mode];
      const rows=research.stability[key+'0.75'].map((r,i)=>[r[0],r[flag+1],research.stability[key+'1.5'][i][flag+1]]);
      const [j,a,b]=rows[point];
      return {rows,title:flag?'Runs that timed out':'Runs with a large deviation',names:['0.75 × rate','1.5 × rate'],
        axis:'Gap exponent j · 24 runs per point',discrete:true,point,ceiling:24,
        stats:[[a+'/24','Lower rate'],[b+'/24','Higher rate']],
        text:`At j = ${j} the rates bracket our predicted local stability threshold. ${['The balanced sum preserves mirror symmetry at both rates.','Serial addition introduces tiny rounding differences. The higher rate can amplify them.','A tiny initial weight change breaks the symmetry even with balanced sums.'][mode]} ${flag?'A timeout leaves eventual convergence open.':'A deviation need not cause a timeout.'}`};
    }
  },
{
    id:'matched',code:'05',title:'Matched kernels',report:'studies/05-matched.md',
    inputs:[option('method','Training',['Gradient steps','Flow time'],0),
            option('metric','Error at most 0.05',['Every example','Mean'],0),
            slider('small','Factor exponent j',2,12,12,2)],
    method:'Two rotated datasets have identical row geometry, labels, joint second moments, initial predictions, initial gradient kernel and first update in a three-factor model. A has rows with two weak factors of size 2⁻ʲ. B has a larger and smaller factor with the same initial product. We trained all parameters at rate 0.05. Each point in the discrete experiment gave the same counts in 16 checks. The flow curves come from integrating the exact row equations.',
    file:'product_gd.csv',
    compute({method,metric,small}){
      const k=1+4*method+2*metric;
      const point=small/2-1;
      const rows=research.products.map(row=>[row[0],row[k],row[k+1]]);
      const [j,a,b]=rows[point];
      return {rows,title:method?'Flow time to target':'Steps to target',names:['Dataset A','Dataset B'],
        axis:'Factor exponent j · log vertical scale',discrete:true,log:true,point,pointKey:'small',
        stats:[[compact(a/b)+'×','Measured ratio'],['1×','Frozen ratio']],
        text:`At j = ${j}, A needs ${pretty(a)} ${method?'time units':'steps'} and B needs ${pretty(b)}. Two weak features grow slowly together. A strong feature paired with a weaker one accelerates the start. The initial kernel sees only their product.`};
    }
  },
{
    id:'brackets',code:'06',title:'Parentheses',report:'studies/06-parentheses.md',
    inputs:[option('family','Operation on 16 symbols',research.brackets.map(r=>r.name),5),
            slider('capacity','Product units',0,140,64,1)],
    method:'Each operation has the form x ∗ y = x + P(y) using four-bit coordinatewise addition modulo two. The curves give the smallest possible normalized squared error on all 4,096 triples, with centered one-hot targets. Each product unit multiplies three learned scalar lookups and has a learned vector readout. The optimum is computed from character coefficients. This is a representation limit. Classification and training dynamics are separate questions.',
    file:'brackets_exact.csv',
    compute({family,capacity}){
      const {rank,code,matrix}=research.brackets[family];
      const energy=matrix.flat().map(x=>x*x).sort((a,b)=>b-a);
      const rows=Array.from({length:141},(_,h)=>[h,Math.max(0,15-h)/15,energy.slice(h).reduce((a,b)=>a+b,0)/240]);
      const pct=x=>(100*x).toFixed(1)+'%';
      const [h,l,r]=rows[capacity];
      return {rows,title:'Best achievable error',names:['(x ∗ y) ∗ z','x ∗ (y ∗ z)'],axis:'Number of product units',
        point:capacity,pointKey:'capacity',highlight:true,unitScale:true,
        stats:[[pct(l),'Left error'],[pct(r),'Right error']],
        text:`With ${h} units, these are the lowest errors attainable. Exact scores need 15 units on the left and ${rank} on the right. For the right task, ${code} units suffice to classify every triple correctly. ${family===0?'The group operation is associative.':'The two answers agree on just 1 in 16 triples.'}`};
    }
  },
{
    id:'transfer',code:'06b',title:'Table learning',report:'studies/06-training.md',
    inputs:[option('order','Target expression',['(x ∗ y) ∗ z','x ∗ (y ∗ z)'],1),
            option('pair','Models',['Product widths','Binary trees'],0),
            option('fraction','Triples shown',['25%','50%','100%'],0),
            option('measure','Measurement',['Test accuracy','Train accuracy','Test error','Train error'],0)],
    method:'We trained on random subsets of the Mixed operation table with Adam for 600 updates. Each value averages 12 matched seeds at the indicated checkpoint. Test points were never shown in training. At 100% coverage the chart uses training metrics. Tree L and Tree R each learn a width-32 binary layer, use it twice, and receive no intermediate labels. The product models combine all three symbols at once. Error is squared vector error relative to a zero prediction. The horizontal axis spaces the recorded checkpoints evenly.',
    file:'brackets_primary_summary.csv',
    compute({order,pair,fraction,measure}){
      const prefix=['left','right'][order]+['0.25','0.5','1.0'][fraction];
      const names=pair?['Tree L','Tree R']:['Width 64','Width 256'];
      const [a,b]=(pair?['treeL','treeR']:['64','256']).map(m=>research.transfer[prefix+m]);
      const isTest=fraction!==2 && measure%2===0;
      const accuracy=measure<2;
      const col=(accuracy?1:3)+(isTest?1:0);
      const rows=a.map((r,i)=>[r[0],r[col],b[i][col]]);
      const fmt=v=>accuracy?(100*v).toFixed(2)+'%':(v<.001?v.toExponential(1):v.toFixed(4));
      const last=rows.at(-1);
      const location=isTest?'Unseen':'Training';
      const text=fraction===2?'All triples were shown, so only training metrics are defined.':pair?
        'Which pair the network combines first changes what it can learn. Both trees share a single set of weights across their two merges.':
        'At 25% coverage, both widths get every training label right. The right-bracketed task exposes a large gap on unseen triples. At 50% the wider model recovers.';
      return {rows,title:location+(accuracy?' accuracy':' squared error'),names,
        axis:'Adam updates · recorded checkpoints',discrete:true,point:8,readOnly:true,unitScale:accuracy,adaptive:!accuracy,
        stats:[[fmt(last[1]),names[0]+' · step 600'],[fmt(last[2]),names[1]+' · step 600']],
        text:text+' Values are means over 12 starts on the Mixed operation.'};
    }
  },
  {

    id:'threshold',code:'08',title:'Transfer threshold',report:'studies/08-composition.md',
    inputs:[option('base','Compare with cyclic addition',baseNames.slice(1),2),
            option('measure','Measurement',['Test accuracy','Bits per sign','Largest component'],0),
            option('size','Base symbols',[8,16,32,64,128,256],5),
            selector('density','Examples per hidden sign · c',densityLevels,6)],
    method:'Each ordered pair has a fair hidden sign. A training triple reveals the product of two of them. We know which signs interact. Each triple is independently shown with probability c divided by the number of symbols. A path through training examples determines the answer. The curves show optimal accuracy for a withheld query, independent observed bits per hidden sign, or the fraction of hidden signs in the largest connected component. Each point averages 16 masks. The horizontal axis spaces the ten measured densities evenly. Left returns the first operand, Right returns the second, and Constant returns zero. Permuted adds the first operand to a fixed shuffle of the second.',
    file:'composition_graph_summary.csv',
    compute({base,measure,size,density}){
      const m=8*2**size, names=['Cyclic',baseNames[base+1]];
      const [a,b]=names.map(name=>research.graph[name.toLowerCase()+m]);
      const rows=a.map((r,i)=>[r[0],r[1+measure],b[i][1+measure]]);
      const fmt=measure===1?v=>v.toFixed(4):probability;
      const [c,x,y]=rows[density];
      const title=['Best possible accuracy','Independent bits per sign','Largest component fraction'][measure];
      const text=measure===2?
        (base===2?'For Left, edges never leave their row. The largest component can contain at most 1/'+m+' of all hidden signs. Every valid query also stays in its own row.':'A query has a specific pair of endpoints. The size of the largest connected component alone does not give test accuracy.'):
        'At c = '+c+', the limiting '+(measure===0?'accuracy':'information')+' as the tables grow is '+fmt(a[density][4+measure])+(base===4?' for cyclic addition and '+fmt(b[density][4+measure])+' for Constant. ':' for both operations. ')+(base===4?'The constant operation is unbalanced. Its transfer curve crosses that of addition.':'Both tables are balanced. Their limiting accuracy rises above guessing only when c exceeds 0.5.');
      return {rows,title,names,axis:'Examples per hidden sign · recorded densities',discrete:true,point:density,pointKey:'density',unitScale:true,
        stats:[[fmt(x),'Cyclic · '+m+' symbols'],[fmt(y),names[1]+' · '+m+' symbols']],text};
    }
  },
  {
    id:'signed',code:'08b',title:'Signed gradients',report:'studies/08-composition.md#which-learner-can-use-the-information',
    inputs:[option('base','Base operation',baseNames,0),
            option('size','Base symbols',[8,16],1),
            option('density','Examples per hidden sign · c',[0.5,1,2],1),
            option('trace','Show',['Test vs limit','Test vs theory','Train vs theory'],0)],
    method:'A trainable scalar represents each hidden sign. On a revealed edge with sign Y the training loss is half the squared difference of the two endpoint weights after multiplying the second by Y. We use gradient descent and predict the sign of their product. The finite-step theory comes from the covariance of the updated weights. The limit is optimal test accuracy for the four sampled masks. Each measurement averages 256 Gaussian starts per mask. The horizontal axis spaces checkpoints evenly.',
    file:'composition_learning_summary.csv',
    compute({base,size,density,trace}){
      const key=baseNames[base].toLowerCase()+(8*2**size)+'-'+2**density;
      const table=research.learning[key];
      const rows=table.map(r=>[r[0],r[trace===2?5:2],r[[3,1,4][trace]]]);
      const names=['Measured',trace===0?'Optimal':'Predicted'];
      const last=rows.at(-1);
      return {rows,title:trace===2?'Training accuracy':'Unseen accuracy',names,
        axis:'Gradient steps · recorded checkpoints',discrete:true,point:9,readOnly:true,unitScale:true,
        stats:[[probability(last[1]),'At 256 steps'],[probability(last[2]),trace===0?'Optimal test':'Finite-step theory']],
        text:'With '+baseNames[base]+', the predicted test accuracy at step 256 is '+probability(table.at(-1)[1])+'. '+(trace===0?'Only a path of at most twice the step count can give this learner an advantage on an unseen example.':'Near-overlap is expected. The prediction averages over all Gaussian starts, while the measurements use 256 per mask.')};
    }
  },
  {
    id:'words',code:'09',title:'New lengths',report:'studies/09-transfer.md',
    inputs:[option('order','Which pair merges first?',['Left','Right'],0),
            option('compare','Use one known pair',['Decode','Add to loss','Compare both'],0),
            option('point','Inspect word length',[2,3,4,5,6,7],0),
            selector('replicate','Paired seed',['Mean',...Array.from({length:64},(_,i)=>9100+i)],0)],
    method:'A shared binary layer trained for 600 Adam steps on 25% of the Mixed triples. We evaluate all 256 pairs, the remaining 3,072 unseen triples and 8,192 sampled words at each longer length. No pair means triple training alone. Added to loss uses one extra randomly chosen pair during training. Decoded uses the same pair to reconstruct a discrete rule from the first model by querying at most 272 triple predictions. The decoder knows the grouping and assumes each row and column is a permutation. Each data point is one seed or the mean of 64 seeds.',
    file:'word_transfer.csv',
    compute({order,compare,point,replicate}){
      const keys=[['none','decode'],['none','loss'],['loss','decode']][compare];
      const names=keys.map(key=>({none:'No pair',loss:'Added to loss',decode:'Decoded'})[key]);
      const [a,b]=keys.map(k=>research.words[(order?'right':'left')+k][replicate]);
      const rows=a.map((v,i)=>[i+2,v,b[i]]);
      const total=[256,3072,8192,8192,8192,8192][point].toLocaleString('en-US');
      const text=(replicate?'Seed '+(9099+replicate):'Mean over 64 seeds')+' · '+total+(point===1?' unseen triples':' words of length '+(point+2))+' per seed. '+
        (compare===2?'Both methods get one true pair. Only the decoder explicitly uses the fact that every row and column lists all 16 symbols.':
        order?'With right grouping, two different unit-mass binary maps can give every triple score exactly. They disagree on every even-length answer.':
        'With left grouping, 32,768 signed binary maps can solve every triple. Repeating an internal sign change twice hides it at odd lengths.');
      return {rows,title:'Accuracy at new lengths',names,axis:'Symbols in each word',point,discrete:true,unitScale:true,
        stats:[[probability(a[point]),names[0]],[probability(b[point]),names[1]]],text};
    }
  },
  {
    id:'width',title:'Network width',report:'PILOT.md#4-how-far-can-initialization-predict-training',
    inputs:[labels,option('point','Inspect hidden units',['64','256','1,024','4,096'],0)],
    method:'We took 128 handwritten digits with balanced odd and even labels. The linearized model uses the initial gradient kernel to predict time to MSE ≤ 0.05. The trainable model updates both layers. The chart shows 20-run medians. Percentage errors are computed before taking medians.',
    file:'runs.csv',
    compute({labels, point}) {
      const rows = research.widths[labels?'shuffled':'parity'];
      const [m,real,pred,error] = rows[point];
      return {rows,title:'Steps to target',names:['Measured','Predicted'],axis:'Hidden units · discrete settings',discrete:true,point,
        stats:[[pretty(real),'Measured steps'],[pretty(pred),'Predicted steps']],
        text:`At width ${pretty(m)}, the median absolute prediction error was ${error.toFixed(1)}%. The prediction freezes the gradients at initialization. The measured network can change them during training.`};
    }
  },
  {
    id:'noise',title:'Input noise',report:'PILOT.md#2-separate-memorization-from-generalization-on-digits',
    inputs:[option('metric','Measurement',['Loss target','Test accuracy','Perfect fit'],0),
            option('point','Inspect noise level',['0','0.25','0.5','0.75','1'],0)],
    method:'We mixed each centered digit with an independent random direction and normalized the result. At level 1 there is no image signal. The test target is always true parity. The chart uses 20-run medians at width 256. Perfect fit is the first step with all training signs correct. Test accuracy is evaluated at the first training MSE ≤ 0.05.',
    file:'runs.csv',
    compute({metric,point}) {
      const {parity,shuffled} = research.noise;
      const rows = parity.map((row,i)=>[row[0], row[metric+1], shuffled[i][metric+1]]);
      const [level, a, b] = rows[point];
      const suffix = metric===1 ? '%' : '';
      return {rows, title:['Steps to loss target','Held-out accuracy (%)','Steps to perfect fit'][metric],
        names:['True parity','Shuffled'],discrete:true,axis:'Noise mixing parameter',point,
        stats:[[pretty(+a.toFixed(1))+suffix,'True parity'],[pretty(+b.toFixed(1))+suffix,'Shuffled labels']],
        text:`At noise level ${level}, the network trained on shuffled labels got ${shuffled[point][2].toFixed(1)}% of held-out parity labels right. Replacing the digits entirely with noise made fitting shuffled labels faster in all 20 runs.`};
    }
  }
];

// Abramowitz and Stegun 26.2.17 for the upper tail of a standard normal.
function tail(z) {
  const t = 1/(1+.2316419*z);
  return Math.exp(-z*z/2)/Math.sqrt(2*Math.PI) * t *
    (.319381530 + t*(-.356563782 + t*(1.781477937 + t*(-1.821255978 + t*1.330274429))));
}

let study, state, result;
const svg = $('chart');
function draw() {
  if (!result) return;
  const {rows,names,discrete,threshold,point} = result;
  const W = svg.clientWidth, H = svg.clientHeight;
  if (W < 80 || H < 80) return;
  const left = W<420 ? 39 : 51, right = W-19, top=12, bottom=H-29;
  const n = rows.length-1;
  const max = Math.max(...rows.map(r=>Math.max(r[1],r[2])));
  const dy = discrete && !result.unitScale ? Math.max(1,Math.ceil(max/4/(max>500?50:10))*(max>500?50:10)) : .25;
  const min = Math.min(...rows.map(r=>Math.min(r[1],r[2])));
  const low = result.log ? Math.floor(Math.log10(min)) : 0;
  const range = result.adaptive ? Math.ceil(max*4)/4 : result.ceiling;
  const high = result.log ? Math.max(low+1,Math.ceil(Math.log10(max))) : (range || 4*dy);
  const lines = result.log ? Math.min(5,high-low) : 4;
  const logMark = z => {
    const power=Math.round(z);
    if(power!==z) return compact(10**z);
    return power>=-2 && power<=3 ? pretty(10**power) : '10'+String(power).split('').map(v=>v==='-'?'⁻':'⁰¹²³⁴⁵⁶⁷⁸⁹'[+v]).join('');
  };
  const x = i => left + i*(right-left)/n;
  const y = a => bottom - ((result.log ? Math.log10(a) : a)-low)*(bottom-top)/(high-low);
  let s = '';
  const line = (x1,y1,x2,y2,attrs='')=>`<path d="M${x1} ${y1}L${x2} ${y2}" stroke="#29313c" ${attrs}/>`;
  for(let j=0;j<=lines;j++) {
    const level = result.log ? Math.round(low+j*(high-low)/lines) : j*high/lines;
    const z = y(result.log ? 10**level : level);
    s+=line(left,z,right,z);
    s+=`<text x="${left-10}" y="${z+4}" text-anchor="end">${result.log?logMark(level):pretty(level)}</text>`;
  }
  const ticks = discrete ? Math.min(n, W<410?5:11) : Math.min(n, W<480?4:6);
  for(let k=0;k<=ticks;k++) {
    const i = Math.round(k*n/ticks);
    s+=`<text x="${x(i)}" y="${H-6}" text-anchor="middle">${pretty(rows[i][0])}</text>`;
  }
  if(threshold) s+=line(left,y(.05),right,y(.05),'stroke-dasharray="5 5" style="stroke:#707882"')+
    `<text text-anchor="end" x="${right}" y="${y(.05)-7}">0.05</text>`;
  if(discrete || result.highlight) s+=line(x(point),top,x(point),bottom,'stroke-dasharray="3 4" style="stroke:#7b8290"');
  for(const k of [1,0]) {
    const col=palette[k], coord=i=>`${x(i).toFixed(2)},${y(rows[i][k+1]).toFixed(2)}`;
    const path = 'M'+rows.map((_,i)=>coord(i)).join('L');
    if(!discrete) s+=`<defs><linearGradient id="g${k}" x2="0" y2="1"><stop stop-color="${col}" stop-opacity=".15"/><stop offset="1" stop-color="${col}" stop-opacity="0"/></linearGradient></defs><path d="${path}L${right},${bottom}H${left}Z" fill="url(#g${k})"/>`;
    s+=`<path d="${path}" stroke="${col}" stroke-width="2.6" stroke-linejoin="round" fill="none" ${k===1 && rows.every(r=>r[1]===r[2])?'style="stroke-width:6"':''}/>`;
    rows.forEach((r,i)=>{
      if(!discrete && !(result.highlight && i===point) && !(threshold && r[k+1]<=.05 && rows[i-1]?.[k+1]>.05)) return;
      const radius=(i===point ? 6 : 4);
      s+=`<g transform="translate(${coord(i)})" stroke="#10141b" stroke-width="1.6" fill="${col}">`+
        (k===0?`<circle r="${radius}"/>`:`<rect x="-${radius}" y="-${radius}" width="${2*radius}" height="${2*radius}" rx="1"/>`)+'</g>';
    });
  }
  svg.innerHTML = s+'<g id="cursor" visibility="hidden"></g>';
  svg.setAttribute('aria-label',result.title+' by '+result.axis+'. '+names.join(' and ')+'. '+result.text);
  const tip=$('tip');
  tip.hidden=true;
  function inspect(i) {
    const row=rows[i];
    $('cursor').innerHTML=line(x(i),top,x(i),bottom,'style="stroke:#97a5b8" stroke-dasharray="3 4"')+
      palette.map((c,k)=>`<circle cx="${x(i)}" cy="${y(row[k+1])}" r="4.5" fill="${c}" stroke="#10141b"/>`).join('');
    $('cursor').setAttribute('visibility','visible');
    tip.innerHTML=`<strong>${result.axis.split(' ·')[0]} · ${pretty(row[0])}</strong>`+names.map((name,k)=>
      `<br><span style="color:${palette[k]}">${name}</span> &nbsp; ${pretty(row[k+1])}`).join('');
    tip.hidden=false;
    tip.style.top='11px';
    tip.style.left=Math.max(0,Math.min(W-tip.offsetWidth,x(i)>W*.55?x(i)-tip.offsetWidth-12:x(i)+12))+'px';
  }
  let current=point??0;
  const hide=()=>{tip.hidden=true;$('cursor').setAttribute('visibility','hidden')};
  const index=e=>Math.max(0,Math.min(n,Math.round(n*(e.clientX-svg.getBoundingClientRect().left-left)/(right-left))));
  svg.onpointermove=e=>inspect(current=index(e));
  svg.onpointerleave=hide;
  svg.onclick=e=>{
    const i=index(e);
    if(result.pointKey){
      const slider = $(result.pointKey);
      slider.value = +slider.min+i*Number(slider.step);
      slider.dispatchEvent(new Event('input'));
    } else if(discrete && !result.readOnly) $('inputs').querySelectorAll('[data-key="point"] button')[i].click();
    inspect(i);
  };
  svg.setAttribute('tabindex','0');
  svg.onblur=hide;
  svg.onkeydown=e=>{
    if(e.key==='Escape') hide();
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault();
      inspect(current=Math.min(n,Math.max(0,current+(e.key==='ArrowRight'?1:-1))));
    }
  };
}

function update() {
  if(study.id==='transfer'){
    const opts=$('inputs').querySelectorAll('[data-key="measure"] button');
    opts.forEach((btn,i)=>{btn.disabled=state.fraction===2 && i%2===0});
    if(state.fraction===2 && state.measure%2===0){
      ++state.measure;
      opts.forEach((btn,i)=>btn.setAttribute('aria-pressed',i===state.measure));
    }
  }
  result=study.compute(state);
  $('chart-title').textContent=result.title;
  $('axis').textContent=result.axis;
  $('legend').innerHTML=result.names.map((name,i)=>`<span><i style="--key:${palette[i]}"></i>${name}</span>`).join('');
  $('stats').innerHTML=result.stats.map(([value,label])=>`<div><strong>${value}</strong><small>${label}</small></div>`).join('');
  $('interpretation').textContent=result.text;
  draw();
}

function setStudy(next) {
  study=next;
  const number=studies.indexOf(study);
  [...$('tabs').children].forEach((button,i)=>button.setAttribute('aria-pressed',i===number));
  const active=$('tabs').children[number];
  const box=active.getBoundingClientRect(), strip=$('tabs').getBoundingClientRect();
  if(box.left<strip.left || box.right>strip.right) $('tabs').scrollLeft+=box.left-strip.left-12;
  $('report').href=repo+study.report;
  $('control-title').textContent=(number<3||study.id==='brackets')?'Parameters':'Compare runs';
  $('methods').open=false;
  $('method-body').innerHTML=`<p>${study.method}</p><a href="${repo+study.report}">Full study ↗</a>`+
    (study.file?`<a href="${repo}results/${study.file}">Raw measurements ↗</a>`:'');
  state={};
  $('inputs').replaceChildren();
  for(const field of study.inputs){
    const {name,label,values,min,max,initial}=field;
    state[name]=initial;
    const block=document.createElement('div');
    block.dataset.key=name;
    if(values){
      block.innerHTML=`<fieldset><legend>${label}</legend><div class="choice">${values.map((v,i)=>`<button type="button" aria-pressed="${i===initial}">${v}</button>`).join('')}</div></fieldset>`;
      const choices=block.querySelectorAll('button');
      choices.forEach((b,i)=>b.onclick=()=>{
        state[name]=i;
        choices.forEach(c=>c.setAttribute('aria-pressed',b===c));
        update();
      });
    } else {
      block.innerHTML=`<div class="field-label"><label for="${name}">${label}</label><output for="${name}"></output></div><input type="range" id="${name}" min="${min}" max="${max}" step="${field.step}" value="${initial}"><div class="limits"><span>${field.marks?.[0]??min}</span><span>${field.marks?.at(-1)??max}</span></div>`;
      const input=block.querySelector('input');
      function display(){
        state[name]=input.valueAsNumber;
        block.querySelector('output').value=field.marks?.[state[name]]??state[name].toFixed(field.step>=1?0:field.step===.001?3:2);
        input.style.setProperty('--val',(state[name]-min)*100/(max-min)+'%');
      }
      input.oninput=()=>{display();update()};
      display();
    }
    $('inputs').append(block);
  }
  update();
}

studies.forEach((s,i)=>{
  const button=document.createElement('button');
  button.innerHTML=`<span>${s.code || (["00","00b","01","02"][i] ?? (s.id==="width"?"P1":"P2"))}</span>${s.title}`;
  button.onclick=()=>{
    setStudy(s);
    const query=new URL(location.href);
    query.searchParams.set('study',s.id);
    history.replaceState(null,'',query);
  };
  $('tabs').append(button);
});
$('reset-all').onclick=()=>setStudy(study);
const initialStudy=new URLSearchParams(location.search).get('study');
setStudy(studies.find(s=>s.id===initialStudy) || studies[2]);
new ResizeObserver(draw).observe($('plot'));
research.findings.slice().sort((a,b)=>b[0].localeCompare(a[0],undefined,{numeric:true})).forEach(([id,kind,path,text])=>{
  const entry=document.createElement('a');
  entry.className='entry';
  entry.id=id;
  entry.href=repo+path;
  entry.dataset.kind=kind.toLowerCase();
  entry.innerHTML='<span class="mono"></span><div><h3></h3><p></p></div><svg class="icon"><use href="#arrow"/></svg>';
  entry.querySelector('span').textContent=id;
  entry.querySelector('h3').textContent=kind;
  entry.querySelector('p').textContent=text;
  $('entries').append(entry);
});

function filterLog(){
  const query=$('find').value.toLowerCase().trim();
  const category=$('evidence').value;
  let matches=0;
  for(const entry of $('entries').children){
    entry.hidden=!(entry.dataset.kind.includes(category) && entry.textContent.toLowerCase().includes(query));
    if(!entry.hidden) matches++;
  }
  $('matches').textContent=matches+' of '+research.findings.length+' findings';
}
$('find').oninput=$('evidence').onchange=filterLog;
filterLog();
