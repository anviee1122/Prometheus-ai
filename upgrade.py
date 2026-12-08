import math, json, ast

def compute(mode,q):
    if mode=='math':
        import sympy as s
        def parse(n):
            if isinstance(n,ast.Constant) and type(n.value) in (int,float) and abs(n.value)<1e9:return s.Rational(str(n.value))
            if isinstance(n,ast.Name) and n.id in ('x','y','z'):return s.Symbol(n.id)
            if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return -parse(n.operand)
            if isinstance(n,ast.BinOp):
                a,b=parse(n.left),parse(n.right)
                if isinstance(n.op,ast.Add):return a+b
                if isinstance(n.op,ast.Sub):return a-b
                if isinstance(n.op,ast.Mult):return a*b
                if isinstance(n.op,ast.Div):return a/b
                if isinstance(n.op,ast.Pow) and b.is_Integer and abs(b)<=8:return a**b
            raise ValueError('Use arithmetic, x/y/z and integer powers up to 8.')
        if len(q)>200:raise ValueError('Expression too long')
        a=parse(ast.parse(q,mode='eval').body); x=s.Symbol('x')
        return 'Simplified: '+str(s.simplify(a))+'\n\nDerivative with respect to x: '+str(s.diff(a,x)),[]
    if mode=='ml':
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_squared_error,r2_score
        import numpy as np
        d=json.loads(q); x=np.asarray(d['x'],dtype=float).reshape(-1,1); y=np.asarray(d['y'],dtype=float)
        if not 10<=len(x)<=500 or y.shape!=(len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Provide 10–500 finite paired observations.')
        a,b,c,e=train_test_split(x,y,test_size=.3,random_state=42); m=LinearRegression().fit(a,c); p=m.predict(b)
        return f'Linear regression; held-out test set: {len(e)} observations.\n\nSlope: {m.coef_[0]:.6g}\n\nIntercept: {m.intercept_:.6g}\n\nMSE: {mean_squared_error(e,p):.6g}\n\nR²: {r2_score(e,p):.6g}',[]
    if mode=='simulation':
        parts=q.split(); model='decay' if len(parts)==1 else parts[0]; k=float(parts[-1]);
        if not math.isfinite(k) or not 0<=k<=10:raise ValueError('Parameter must be between 0 and 10')
        funcs={'decay':lambda t:math.exp(-k*t),'oscillation':lambda t:math.cos(k*t),'logistic':lambda t:1/(1+9*math.exp(-k*t))}
        if model not in funcs:raise ValueError('Use decay, oscillation or logistic followed by parameter.')
        return 'Executed '+model+' analytical model; not empirical evidence.',[{'x':i/10,'y':funcs[model](i/10)} for i in range(101)]
    raise ValueError('Unknown computation')
