import jax
import functools
def domain_randomize(model,rng,friction_range=(0.4,1.4),
                     added_mass_range=(-1.0,2.0),base_body_name_id=None):
    '''
    
    '''
    @jax.vmap
    def sample(key):
        k_friction,k_mass,=jax.random.split(key)
        scale=jax.random.uniform(k_friction,minval=friction_range[0],maxval=friction_range[1])
        friction=model.geom_friction.at[:,0].set(model.geom_friction[:,0]*scale)
        mass=model.body_mass
        if base_body_name_id is not None:
            added=jax.random.uniform(k_mass,minval=added_mass_range[0],maxval=added_mass_range[1])
            mass=mass.at[base_body_name_id].add(added)

        return friction,mass

    friction,mass=sample(rng)

    # 告诉vmap,每个输入参数应该怎么分配给不同的并行环境
    in_axes=jax.tree_util.tree_map(lambda _:None,model)
    in_axes=in_axes.tree_replace({"geom_friction": 0, "body_mass": 0})
    model=model.tree_replace({"geom_friction": friction, "body_mass": mass})
    return model,in_axes

def make_randomization_fn(env,**kwargs):
    return functools.partial(domain_randomize,base_body_name_id=int(env.base_body_id),**kwargs)