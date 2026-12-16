// Geometry in arbitrary drawing units. X is the shaft axis, inlet at -X.
// Each row has one editable airfoil mesh. Repetitions share that mesh.
const TAU = 2 * Math.PI;
const {sin, cos, sqrt, PI} = Math;
export const spools = {fixed: 0, low: 0.5, high: 1};
export const sensors = [
  {id: 'S03', name: 'HP compressor exit', channel: 'T30', at: [0.61, 0.62, 0.50]},
  {id: 'S04', name: 'LP turbine exit', channel: 'T50', at: [3.71, 0.75, 0.59]}
];

export function engineParts(T) {
  const parts = [];
  let section = 'Fan';
  // A regular two-parameter surface keeps span and chord lines independent
  // of tessellation. UVs are also useful when editing the exported GLB.
  function surface(n, m, fn) {
    const xyz = [], uv = [], faces = [];
    for (let j = 0; j <= m; j++) {
      for (let i = 0; i <= n; i++) {
        const u = i/n, v = j/m;
        xyz.push(...fn(u, v));
        uv.push(u, v);
        if (i && j) {
          const d = j*(n+1)+i, a = d-n-2;
          faces.push(a, a+1, d, a, d, d-1);
        }
      }
    }
    const geo = new T.BufferGeometry();
    geo.setIndex(faces);
    geo.setAttribute('position', new T.Float32BufferAttribute(xyz, 3));
    geo.setAttribute('uv', new T.Float32BufferAttribute(uv, 2));
    geo.computeVertexNormals();
    // At an airfoil edge the pressure and suction surfaces meet. Borrow
    // the adjacent normal for the coincident vertex of the end cap.
    const normals=geo.attributes.normal;
    for(let i=0;i<normals.count;i++){
      if(normals.getX(i)||normals.getY(i)||normals.getZ(i)) continue;
      normals.copyAt(i,normals,i%(n+1)===0?i+1:i-1);
    }
    return geo;
  }
  function part(name, geo, finish, grid, opts={}) {
    const {count=1, phase=0, motion='fixed', layer='body'} = opts;
    const instances = Array.from({length:count}, (_, i) =>
      new T.Matrix4().makeRotationX(phase + TAU*i/count));
    parts.push({section, name, geo, finish, grid, motion, layer, instances});
  }
  function lathe(name, profile, finish, grid, opts={}) {
    const {start=0, arc=TAU, segments=112} = opts;
    const geo=surface(profile.length-1, segments, (u,v) => {
      const [x,r] = profile[Math.round(u*(profile.length-1))];
      return [x, r*cos(start+arc*v), r*sin(start+arc*v)];
    });
    if(arc===TAU) {
      // Weld the shading across the periodic UV seam. The duplicate UV
      // vertices must remain separate for interpolation around the axis.
      geo.userData.periodic=true;
      const n=geo.attributes.normal;
      for (let i=0;i<profile.length;i++) {
        const k=i+segments*profile.length;
        const a=new T.Vector3().fromBufferAttribute(n,i);
        const b=new T.Vector3().fromBufferAttribute(n,k);
        a.add(b).normalize();
        n.setXYZ(i,a.x,a.y,a.z);
        n.setXYZ(k,a.x,a.y,a.z);
      }
    }
    part(name,geo,finish,grid,opts);
  }
  function ring(x,r,w,h,finish,opts={}) {
    lathe('Flange', [[x-w,r],[x-w*.72,r+h],[x+w*.72,r+h],[x+w,r]],
      finish, [1,opts.ribs||0], opts);
  }
  function tube(name, points, r, finish, opts={}) {
    const spline = new T.CatmullRomCurve3(points.map(p => new T.Vector3(...p)));
    part(name, new T.TubeGeometry(spline, opts.steps||28, r, opts.sides||8),
      finish, opts.grid||[0,0], opts);
  }
  function bolts(x,r,count,size,opts={}) {
    const g = new T.CylinderGeometry(size*.77,size,size*1.35,6);
    g.translate(x,r,0);
    part('Hex fasteners',g,'bright',[0,0],{count,...opts});
  }

  // Twisted, swept airfoils with a finite trailing edge. The two sides of the
  // section meet at the leading edge and have a shared, cambered mean line.
  function row(name,x,root,tip,chord,count,motion,opts={}) {
    const {fan=false, stator=false, finish='steel', sweep=0, lean=0,
      pitch=[.51,1.04], phase=0, layer='body', thickness=.098} = opts;
    const sign = stator ? -1 : 1;
    function foil(u,v,side) {
      const r = root+(tip-root)*v;
      const c = chord*(fan ? .55+.52*v+.045*sin(PI*v) : 1-.08*v);
      const beta = pitch[0]+(pitch[1]-pitch[0])*v;
      const t = 5*thickness*(.2969*sqrt(u)-.126*u-.3516*u*u+.2843*u**3-.1036*u**4);
      const bow = (.085+.026*(1-v))*sin(PI*u);
      const s = (u-.5)*c;
      const h = c*(bow+side*t);
      const a = sign*((s*sin(beta)+h*cos(beta))/r + lean*v**1.65);
      const axial = x + s*cos(beta)-h*sin(beta) + sweep*(1.55*v*v-.55*v);
      return [axial,r*cos(a),r*sin(a)];
    }
    const optsRow = {count,motion,phase,layer};
    for (const side of [-1,1]) {
      const g = surface(fan?24:7,fan?32:6,(u,v)=>foil(u,v,side));
      part(name+(side===1?' · pressure':' · suction'),g,finish,
        fan?[7,15]:[2,4],optsRow);
    }
    for (const v of [0,1]) {
      part(name+' · platform',surface(fan?24:7,1,(u,k)=>foil(u,v,2*k-1)),
        'bright',[0,0],optsRow);
    }
    if (fan) {
      for (const u of [0,1]) {
        tube('Polished edge',Array.from({length:10},(_,i)=>foil(u,i/9,0)),
          u ? .006 : .012, u ? 'bright' : 'ice',optsRow);
      }
    }
  }

  const low = {motion:'low'}, high = {motion:'high'};
  const skin = {layer:'skin'}, cover = {layer:'cover'};
  const drum = {layer:'drum'}, core = {layer:'core'};
  const inlet = {layer:'inlet'};
  const shroud = {layer:'shroud'};

  lathe('Ogive spinner',[[-4.48,.004],[-4.46,.079],[-4.4,.15],[-4.28,.25],
    [-4.12,.345],[-3.97,.41],[-3.79,.477],[-3.67,.51],[-3.17,.54]],
    'alloy',[14,32],low);
  ring(-3.89,.44,.015,.012,'ice',low);
  ring(-3.73,.497,.022,.016,'bright',low);
  ring(-3.64,.51,.025,.014,'dark',low);
  bolts(-3.684,.51,20,.022,low);
  row('Wide chord fan',-3.49,.508,2.047,.815,20,'low',
    {fan:true,finish:'fan',pitch:[.34,1.10],sweep:.106,lean:.29,thickness:.071});
  lathe('Fan disk',[[-3.41,.532],[-3.16,.551],[-3.06,.63],[-2.91,.652],[-2.8,.66]],
    'steel',[7,40],low);
  row('Outlet guide vanes',-2.975,.636,2.056,.29,34,'fixed',
    {stator:true,phase:.082,pitch:[.44,.68],sweep:.22,finish:'deep',layer:'guide'});
  row('Bypass supports',-2.47,1.01,2.043,.356,10,'fixed',
    {pitch:[.1,.24],sweep:.28,finish:'steel',layer:'guide',thickness:.14});

  section = 'Nacelle';
  lathe('Rolled intake lip',[[-3.71,2.056],[-3.92,2.069],[-4.102,2.114],
    [-4.19,2.17],[-4.22,2.218],[-4.21,2.25],[-4.177,2.285],[-4.108,2.318],
    [-3.974,2.35],[-3.83,2.368]],'alloy',[9,96],inlet);
  ring(-4.206,2.245,.009,.009,'ice',inlet);
  lathe('Acoustic liner',[[-3.92,2.068],[-3.62,2.053],[-3.1,2.059],[-2.64,2.064],
    [-1.76,2.046],[-1.2,2.003],[-.65,1.928],[-.275,1.868]],
    'deep',[24,96],skin);
  lathe('Bypass cowling',[[-3.834,2.368],[-3.62,2.387],[-3.39,2.398],
    [-3.02,2.4],[-2.45,2.377],[-2.05,2.34],[-1.85,2.314],[-1.82,2.287],
    [-1.76,2.307],[-1.445,2.257],[-1.12,2.196],[-.735,2.098],[-.493,2.006],
    [-.275,1.902],[-.275,1.868]],'glass',[21,68],skin);
  for (const [x,r] of [[-3.83,2.364],[-3.4,2.398],[-3,2.397],[-2.41,2.37],
    [-1.86,2.311],[-1.78,2.3],[-1.12,2.192],[-.309,1.91]]) {
    ring(x,r,.023,.013,'bright',{...skin,ribs:96});
  }
  for(const [x,r] of [[-3.91,2.065],[-3.71,2.052],[-3,2.054],[-.299,1.87]]) {
    ring(x,r,.015,.009,'ice',skin);
  }
  bolts(-3.79,2.369,72,.015,skin);
  bolts(-1.715,2.296,56,.02,skin);
  tube('Cowl stringers',[[-3.81,2.37,0],[-3.27,2.406,0],[-2.61,2.393,0],
    [-1.74,2.308,0],[-1,2.17,0],[-.319,1.921,0]],.011,'bright',{count:16,...skin});

  section = 'Shafts';
  lathe('LP shaft',[[-3.2,.166],[-3.08,.184],[-2.93,.164],[3.58,.164],
    [3.9,.185],[4.145,.145]],'ice',[27,20],low);
  lathe('HP shaft',[[-1.58,.232],[-1.36,.219],[2.125,.219],[2.38,.26]],
    'alloy',[18,24],{...high,layer:'sleeve'});
  for(const x of [-2.84,-2.61,-1.69,-1.61,2.41,2.51,3.63,3.81]) {
    ring(x,.165,.04,.05,'bright',low);
  }

  section = 'LP compressor';
  lathe('Splitter nose',[[-2.908,1.062],[-2.935,1.093],[-2.882,1.132],
    [-2.6,1.18],[-2.38,1.219],[-2.1,1.246],[-1.74,1.263],[-1.51,1.255]],
    'alloy',[10,64],cover);
  lathe('Booster drum',[[-2.93,.661],[-2.74,.632],[-2.56,.6],[-2.11,.582],
    [-1.79,.575],[-1.616,.548],[-1.58,.211]],'dark',[16,48],{...low,...drum});
  function stage(x,p,r,R,i,n,motion,turbine=false) {
    const label = (turbine?'T':'C')+(i+1);
    row(label+' rotor',x,r,R,p*.57,n,motion,{...core,phase:.24*i,
      pitch:turbine?[.74,1.05]:[.34,.86],sweep:p*.11,lean:.033,
      finish:turbine?'alloy':'steel'});
    row(label+' stator',x+p*.5,r+.008,R,p*.48,n+6,'fixed',{...core,
      stator:true,phase:i*.13,pitch:[.47,.84],sweep:p*.08,finish:'deep'});
    ring(x,r,.22*p,.029,'bright',{...drum,motion,ribs:n});
    ring(x+p*.48,r,.175*p,.015,'steel',drum);
    ring(x+p*.5,R,.1*p,.015,'bright',{...shroud,ribs:n+6});
    ring(x,R+.017,.04*p,.009,'ice',shroud);
  }
  for(let i=0;i<3;i++) stage(-2.688+i*.354,.354,.601-i*.026,1.054-i*.039,i,26+i*2,'low');
  section = 'HP compressor';
  lathe('HP rotor drum',[[-1.666,.226],[-1.56,.5],[-1.28,.52],[-.72,.561],
    [-.2,.576],[.52,.604],[.65,.537],[.75,.279]],'dark',[24,48],{...high,...drum});
  for(let i=0;i<7;i++) stage(-1.46+i*.298,.298,.5+i*.017,.961-i*.029,i,30+i*2,'high');
  lathe('Compressor casing',[[-2.868,1.074],[-2.59,1.071],[-1.47,.99],
    [-.563,.895],[.637,.8]],'steel',[22,68],shroud);
  lathe('Core fairing',[[-1.51,1.255],[-1.02,1.255],[-.52,1.218],
    [.09,1.161],[.653,1.13],[1.44,1.154],[2.03,1.14],[2.437,1.12],
    [3.024,1.1],[3.687,1.074],[4.01,1.03]],'glass',[32,60],cover);
  for (const [x,r] of [[-2.42,1.214],[-1.58,1.251],[-1.45,1.257],[-.61,1.224],
    [.538,1.134],[.654,1.13],[1.425,1.153],[2.027,1.14],[2.465,1.116],
    [3.01,1.1],[3.682,1.071]]) {
    ring(x,r,.024,.021,'bright',{...cover,ribs:88});
    bolts(x,r+.019,36,.018,cover);
  }
  tube('Service lines',[[-1.48,1.26,0],[-1.29,1.3,0],[-.62,1.26,.05],
    [-.37,1.264,.156],[.52,1.195,.191],[.81,1.24,.15],[1.275,1.25,0],
    [1.73,1.205,0],[1.916,1.15,0]],.015,'bright',{count:8,...cover});

  section = 'Combustor';
  lathe('Diffuser',[[.48,.573],[.63,.559],[.713,.51],[.775,.44],[1.38,.475],
    [1.63,.5],[1.75,.448],[1.815,.26]],'steel',[11,64],drum);
  lathe('Annular liner',[[.647,.778],[.74,.804],[.803,.866],[.946,.892],
    [1.11,.903],[1.201,.898],[1.299,.88],[1.459,.847],[1.68,.806]],
    'alloy',[11,48],{layer:'liner'});
  for(let i=0;i<18;i++) {
    const r = .882+.028*sin(PI*i/17)-.102*(i/17)**3;
    ring(.86+i*.048,r,.011,.012,(i%4===0?'ice':'steel'),{layer:'liner',ribs:60});
  }
  tube('Fuel manifold',[[.616,.913,0],[.711,.956,0],[.857,.967,0],[.91,.892,0]],
    .025,'bright',{count:20,layer:'liner'});
  tube('Swirl cups',[[.664,.681,0],[.771,.669,0],[.863,.663,0],[1.097,.66,0]],
    .126,'bright',{count:14,layer:'injector',grid:[3,8],sides:16,steps:6});
  tube('Flame tubes',[[.942,.67,0],[1.18,.669,0],[1.416,.651,0],[1.688,.65,0]],
    .134,'deep',{count:14,layer:'injector',grid:[12,10],sides:16,steps:8});

  section = 'HP turbine';
  lathe('HP disk',[[1.625,.24],[1.687,.495],[1.875,.502],[2.196,.478],
    [2.302,.44],[2.325,.24]],'dark',[10,48],{...high,...drum});
  stage(1.776,.312,.49,.805,0,34,'high',true);
  stage(2.088,.312,.468,.843,1,32,'high',true);
  section = 'LP turbine';
  lathe('LP disk',[[2.304,.19],[2.349,.424],[2.78,.41],[3.13,.412],[3.498,.435],
    [3.7,.454],[3.768,.234]],'steel',[18,48],{...low,...drum});
  for(let i=0;i<4;i++) stage(2.441+i*.335,.335,.411+i*.005,.876+i*.027,i,32-i*2,'low',true);
  lathe('Turbine casing',[[1.64,.814],[1.8,.829],[2.4,.887],[3.79,.998]],
    'alloy',[20,64],shroud);

  section = 'Exhaust';
  row('Exhaust struts',3.978,.432,.985,.308,10,'fixed',{pitch:[.15,.27],
    thickness:.14,sweep:-.03,finish:'alloy',layer:'guide'});
  lathe('Core nozzle',[[3.816,.999],[4.012,1.031],[4.27,.981],
    [4.656,.858],[4.84,.77],[4.84,.75],[4.56,.836],[4.18,.94],[3.86,.97]],
    'steel',[12,60],{layer:'nozzle'});
  for (const [x,r] of [[3.97,1.024],[4.025,1.026],[4.274,.979],[4.812,.78]]) {
    ring(x,r,.021,.011,'bright',{layer:'nozzle',ribs:56});
  }
  lathe('Tail cone',[[3.651,.436],[3.967,.45],[4.287,.42],[4.786,.301],
    [5.111,.189],[5.49,.016],[5.5,.001]],'alloy',[14,36]);
  ring(4.226,.425,.021,.011,'ice');
  return parts;
}

