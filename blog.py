import torch
import torch.optim as optim
from gpytoolbox import cotangent_laplacian, doublearea
from gpytoolbox import read_mesh
import polyscope as ps
import polyscope.imgui as psim
import numpy as np
from tqdm import tqdm

def angle(a, b):
    return torch.acos(torch.clamp(torch.dot(a, b) / (torch.norm(a) * torch.norm(b) + 1e-8), -1.0, 1.0))

def triangle_angles(v0, v1, v2):
    a0 = angle(v1 - v0, v2 - v0)
    a1 = angle(v2 - v1, v0 - v1)
    a2 = angle(v0 - v2, v1 - v2)
    return a0, a1, a2

def compute_barycentric_areas(V, F):
    n = V.shape[0]
    A = torch.zeros(n, dtype=torch.float32)
    area = doublearea(V, F)/2

    for tri, area in zip(F, area):
        i, j, k = tri
        A[i] += area / 3.0
        A[j] += area / 3.0
        A[k] += area / 3.0
    return A

def compute_angle_energy(V, F):
    energy = 0.0
    target_angle = torch.tensor(torch.pi / 3)
    for tri in F.tolist():
        i, j, k = tri
        v0, v1, v2 = V[i], V[j], V[k]
        a0, a1, a2 = triangle_angles(v0, v1, v2)
        energy += (a0 - target_angle) ** 2
        energy += (a1 - target_angle) ** 2
        energy += (a2 - target_angle) ** 2
    return energy

def fair_mesh_gradient_descent(V, F, num_iters=50, lambda1=0.1, lambda2=0.01, lambda3=1e-3, lr=0.1):
    L = cotangent_laplacian(V, F)

    values = L.data
    rows = np.repeat(np.arange(L.shape[0]), np.diff(L.indptr))
    cols = L.indices
    indices = np.vstack((rows, cols))
    shape = L.shape

    L = torch.sparse_coo_tensor(indices, values, shape)

    A = compute_barycentric_areas(V, F)
    V = torch.from_numpy(V).requires_grad_(True)

    optimizer = optim.SGD([V], lr=lr)

    V_history = []
    energy_history = []
    
    V_history.append(V.detach().cpu().numpy().copy())
    
    print("running gradient descent...")
    for it in tqdm(range(num_iters)):
        optimizer.zero_grad()
        LV = L @ V
        E_mem = 0.5 * torch.sum(V * LV)
        
        LLV = torch.square(LV)
        E_bend = 0.5 * torch.sum(A.unsqueeze(1) * LLV)

        E_angle = compute_angle_energy(V, F)

        loss = lambda1 * E_mem + lambda2 * E_bend + lambda3 * E_angle
        loss.backward()
        optimizer.step()

        V_history.append(V.detach().cpu().numpy().copy())
        energy_history.append({
            'iteration': it + 1,
            'E_mem': E_mem.item(),
            'E_bend': E_bend.item(),
            'E_angle': E_angle.item(),
            'loss': loss.item()
        })
        print(energy_history[-1])
    
    return V_history, energy_history

def main():
    V_orig, F = read_mesh("data/spot_low_resolution.obj")
    
    np.random.seed(42) 
    V_noise = V_orig + np.random.randn(*V_orig.shape) * 0.05  
    
    print("mesh denoising...")
    V_history, energy_history = fair_mesh_gradient_descent(
        V_noise.copy(), F, num_iters=100, lr=0.1
    )
    
    print(f"initial noise level: {np.abs(V_noise - V_orig).mean():.6f}")
    print(f"final improvement: {np.abs(V_history[-1] - V_orig).mean():.6f}")
    print(f"total steps: {len(V_history)}")
    
    ps.init()
    
    bbox_min, bbox_max = V_orig.min(axis=0), V_orig.max(axis=0)
    mesh_width = bbox_max[0] - bbox_min[0]
    offset_x = np.array([mesh_width * 1.2, 0.0, 0.0])
    
    original_mesh = ps.register_surface_mesh("original", V_orig - offset_x, F)
    denoised_mesh = ps.register_surface_mesh("denoised", V_history[0], F)
    noisy_mesh = ps.register_surface_mesh("noisy", V_noise + offset_x, F)

    ps.set_automatically_compute_scene_extents(False)
    bb_min = V_orig.min(axis=0) - offset_x
    bb_max = V_noise.max(axis=0) + offset_x
    ps.set_bounding_box(bb_min, bb_max)
    
    curr_step = 0
    auto_play = False
    show_wireframe = False
    show_energy_info = True
    
    def callback():
        nonlocal curr_step, auto_play, show_wireframe, show_energy_info
        
        _, auto_play = psim.Checkbox("Auto-play", auto_play)
        if auto_play:
            curr_step = (curr_step + 1) % len(V_history)
        
        changed, new_step = psim.SliderInt("denoising Step", curr_step, 0, len(V_history) - 1)
        if changed:
            curr_step = new_step
            auto_play = False
        
        _, show_wireframe = psim.Checkbox("show wireframe", show_wireframe)
        _, show_energy_info = psim.Checkbox("show energy info", show_energy_info)
        
        denoised_mesh.update_vertex_positions(V_history[curr_step])
        
        original_mesh.set_edge_width(1.0 if show_wireframe else 0.0)
        denoised_mesh.set_edge_width(1.0 if show_wireframe else 0.0)
        noisy_mesh.set_edge_width(1.0 if show_wireframe else 0.0)
        
        if show_energy_info and curr_step > 0:
            energy_info = energy_history[curr_step - 1]
            psim.Text(f"Step: {curr_step}/{len(V_history) - 1}")
            psim.Text(f"Iteration: {energy_info['iteration']}")
            psim.Text(f"Total Loss: {energy_info['loss']:.6f}")
            psim.Text(f"Membrane Energy: {energy_info['E_mem']:.6f}")
            psim.Text(f"Bending Energy: {energy_info['E_bend']:.6f}")
            psim.Text(f"Angle Energy: {energy_info['E_angle']:.6f}")
            
            current_error = np.abs(V_history[curr_step] - V_orig).mean()
            psim.Text(f"Mean error: {current_error:.6f}")
        
        psim.Separator()
        progress = curr_step / (len(V_history) - 1) if len(V_history) > 1 else 0
        psim.Text(f"Progress: {progress:.1%}")
        
    
    ps.set_user_callback(callback)
    
    ps.show()

if __name__ == "__main__":
    main()