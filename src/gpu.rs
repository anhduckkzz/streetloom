//! Vulkan 1.3 renderer: cull (compute) -> one indirect draw into a visibility atlas -> resolve (compute).
use crate::scene::*;
use ash::{ext, khr, vk, Device, Entry, Instance as VkInstance};
use std::ffi::{c_void, CStr, CString};

pub type R<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Clone)]
pub struct Config { pub worlds: u32, pub cams: u32, pub w: u32, pub h: u32, pub subdiv: u32, pub actors: usize, pub far: f32, pub small_px: f32, pub cap: u32 }

/// `shared`: an OS handle another API (CUDA) can open, with the size of the allocation behind it.
pub struct Buf { pub raw: vk::Buffer, mem: vk::DeviceMemory, pub size: u64, pub ptr: *mut u8, pub addr: u64, pub shared: Option<(isize, u64)> }
impl Buf { pub fn slice<T: bytemuck::Pod>(&self, n: usize) -> &mut [T] { assert!(!self.ptr.is_null() && n * size_of::<T>() <= self.size as usize); unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, n) } } }

pub struct Gpu {
    _entry: Entry, pub inst: VkInstance, dbg: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub pd: vk::PhysicalDevice, pub dev: Device, pub q: vk::Queue, /** For page binding, which can then run beside the rendering; the same as `q` if there is only one. */ pub q_bind: vk::Queue, pub pool: vk::CommandPool, pub mesh: Option<ext::mesh_shader::Device>,
    mem: vk::PhysicalDeviceMemoryProperties, pub name: String, pub driver: String, pub period: f32, budget: bool, pub can_share: bool, /** Images whose memory can be bound page by page. */ pub sparse: bool, pub uuid: [u8; 16], pub ray: Option<khr::acceleration_structure::Device>, pub scratch_align: u64,
}
pub static VALIDATION_ERRORS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

unsafe extern "system" fn on_msg(_s: vk::DebugUtilsMessageSeverityFlagsEXT, _t: vk::DebugUtilsMessageTypeFlagsEXT, d: *const vk::DebugUtilsMessengerCallbackDataEXT, _u: *mut c_void) -> vk::Bool32 {
    if VALIDATION_ERRORS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 10 { eprintln!("VALIDATION: {}", CStr::from_ptr((*d).p_message).to_string_lossy()) }
    vk::FALSE
}

/// The driver of NVIDIA without a Vulkan loader in between, for Linux.
unsafe fn bare_driver(info: &vk::InstanceCreateInfo, able: &dyn Fn(&VkInstance) -> bool) -> Option<(Entry, VkInstance)> {
    for name in ["libEGL_nvidia.so.0", "libGLX_nvidia.so.0"] {   // the first works without the libraries of X11
        let Ok(lib) = libloading::Library::new(name) else { continue };
        if let Ok(agree) = lib.get::<unsafe extern "system" fn(*mut u32) -> vk::Result>(b"vk_icdNegotiateLoaderICDInterfaceVersion\0") { let mut v = 5; if agree(&mut v) != vk::Result::SUCCESS { continue } }
        let Ok(get) = lib.get::<vk::PFN_vkGetInstanceProcAddr>(b"vk_icdGetInstanceProcAddr\0") else { continue };
        let entry = Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: *get }); std::mem::forget(lib);   // stays loaded, as with the loader
        if let Ok(i) = entry.create_instance(info, None) { if able(&i) { return Some((entry, i)) } i.destroy_instance(None) }
    }
    None
}

impl Gpu {
    /// `street` also turns on mesh shaders, buffer addresses and bindless textures.
    pub fn new(validate: bool, street: bool) -> R<Gpu> { unsafe {
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let layer = CString::new("VK_LAYER_KHRONOS_validation")?;
        let (mut layers, mut exts) = (vec![], vec![]);
        if validate { layers.push(layer.as_ptr()); exts.push(ext::debug_utils::NAME.as_ptr()) }
        let info = vk::InstanceCreateInfo::default().application_info(&app).enabled_layer_names(&layers).enabled_extension_names(&exts);
        let able = |i: &VkInstance| i.enumerate_physical_devices().is_ok_and(|d| d.iter().any(|p| i.get_physical_device_properties(*p).api_version >= vk::API_VERSION_1_3 && (!street || i.enumerate_device_extension_properties(*p).is_ok_and(|e| e.iter().any(|e| e.extension_name_as_c_str() == Ok(ext::mesh_shader::NAME))))));
        let usual = || -> R<(Entry, VkInstance)> { let e = Entry::load().map_err(|_| "no Vulkan loader found; update the graphics driver, or on Linux install libvulkan1")?; let i = e.create_instance(&info, None)?; Ok((e, i)) };
        // In containers such as those of Colab the NVIDIA driver is there, but neither the Vulkan loader nor the file that tells it about the driver.
        let found = match usual() { Ok((e, i)) => if able(&i) || cfg!(windows) { Ok((e, i)) } else { match bare_driver(&info, &able) { Some(b) => { i.destroy_instance(None); Ok(b) } None => Ok((e, i)) } }, Err(e) => if cfg!(windows) { Err(e) } else { bare_driver(&info, &able).ok_or(e) } };
        let (entry, inst) = found?;
        let dbg = if validate {
            let d = ext::debug_utils::Instance::new(&entry, &inst);
            let ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION).pfn_user_callback(Some(on_msg));
            let m = d.create_debug_utils_messenger(&ci, None)?; Some((d, m))
        } else { None };
        // Prefer a discrete GPU: laptops usually expose the integrated one too.
        let rank = |p: &vk::PhysicalDevice| match inst.get_physical_device_properties(*p).device_type { vk::PhysicalDeviceType::DISCRETE_GPU => 0, vk::PhysicalDeviceType::INTEGRATED_GPU => 1, _ => 2 };
        let pd = inst.enumerate_physical_devices()?.into_iter().filter(|p| inst.get_physical_device_properties(*p).api_version >= vk::API_VERSION_1_3)
            .min_by_key(rank).ok_or("no Vulkan 1.3 GPU found")?;
        let mut drv = vk::PhysicalDeviceDriverProperties::default(); let mut ids = vk::PhysicalDeviceIDProperties::default(); let mut asp = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv).push_next(&mut ids).push_next(&mut asp);
        inst.get_physical_device_properties2(pd, &mut p2);
        let (name, period) = (p2.properties.device_name_as_c_str()?.to_string_lossy().into_owned(), p2.properties.limits.timestamp_period);
        let (uuid, scratch_align) = (ids.device_uuid, asp.min_acceleration_structure_scratch_offset_alignment.max(1) as u64);
        let driver = drv.driver_info_as_c_str()?.to_string_lossy().into_owned();
        let need = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let fam = inst.get_physical_device_queue_family_properties(pd).iter().position(|f| f.queue_flags.contains(need) && f.timestamp_valid_bits > 0).ok_or("no graphics queue")? as u32;
        let have = inst.enumerate_device_extension_properties(pd)?;
        let budget = have.iter().any(|e| e.extension_name_as_c_str() == Ok(ext::memory_budget::NAME));
        let mut dexts: Vec<_> = if budget { vec![ext::memory_budget::NAME.as_ptr()] } else { vec![] };
        if street {
            if !have.iter().any(|e| e.extension_name_as_c_str() == Ok(ext::mesh_shader::NAME)) { return Err("this GPU or driver has no VK_EXT_mesh_shader".into()) }
            dexts.push(ext::mesh_shader::NAME.as_ptr());
        }
        let has = |n: &CStr| have.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
        #[cfg(windows)] let share = khr::external_memory_win32::NAME; #[cfg(not(windows))] let share = khr::external_memory_fd::NAME;
        let can_share = street && has(share); if can_share { dexts.push(share.as_ptr()) }
        let rays = street && has(khr::acceleration_structure::NAME) && has(khr::ray_query::NAME) && has(khr::deferred_host_operations::NAME);
        if rays { dexts.extend([khr::acceleration_structure::NAME.as_ptr(), khr::ray_query::NAME.as_ptr(), khr::deferred_host_operations::NAME.as_ptr()]) }
        let (mut fa, mut fr) = (vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true), vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true));
        let sf = inst.get_physical_device_features(pd); let sparse = street && sf.sparse_binding != 0 && sf.sparse_residency_image2_d != 0 && inst.get_physical_device_queue_family_properties(pd)[fam as usize].queue_flags.contains(vk::QueueFlags::SPARSE_BINDING);
        let f = vk::PhysicalDeviceFeatures::default().shader_clip_distance(true).depth_clamp(street).sampler_anisotropy(street).texture_compression_bc(street).shader_int64(street).multi_draw_indirect(street).sparse_binding(sparse).sparse_residency_image2_d(sparse);
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().storage_buffer8_bit_access(true).shader_int8(true)
            .buffer_device_address(street).scalar_block_layout(street).descriptor_indexing(street).runtime_descriptor_array(street).shader_sampled_image_array_non_uniform_indexing(street).descriptor_binding_partially_bound(street);
        let mut fm = vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true).dynamic_rendering(true).maintenance4(true).shader_demote_to_helper_invocation(street);
        let nq = inst.get_physical_device_queue_family_properties(pd)[fam as usize].queue_count.min(if sparse { 2 } else { 1 }); let qi = [vk::DeviceQueueCreateInfo::default().queue_family_index(fam).queue_priorities(&[1.0, 1.0][..nq as usize])];
        let mut di = vk::DeviceCreateInfo::default().queue_create_infos(&qi).enabled_features(&f).enabled_extension_names(&dexts).push_next(&mut f12).push_next(&mut f13);
        if street { di = di.push_next(&mut fm).push_next(&mut f11) } if rays { di = di.push_next(&mut fa).push_next(&mut fr) }
        let dev = inst.create_device(pd, &di, None)?;
        let ray = rays.then(|| khr::acceleration_structure::Device::new(&inst, &dev));
        let mesh = street.then(|| ext::mesh_shader::Device::new(&inst, &dev));
        let q = dev.get_device_queue(fam, 0); let q_bind = dev.get_device_queue(fam, nq - 1);
        let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(fam).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)?;
        let mem = inst.get_physical_device_memory_properties(pd);
        Ok(Gpu { _entry: entry, inst, dbg, pd, dev, q, q_bind, pool, mesh, mem, name, driver, period, budget, can_share, sparse, uuid, ray, scratch_align })
    } }

    /// Device-local memory this process uses right now, as the driver reports it.
    pub fn vram(&self) -> Option<u64> { unsafe {
        if !self.budget { return None }
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        self.inst.get_physical_device_memory_properties2(self.pd, &mut p);
        let heaps = p.memory_properties;
        Some((0..heaps.memory_heap_count as usize).filter(|&i| heaps.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|i| b.heap_usage[i]).sum())
    } }

    fn alloc(&self, req: vk::MemoryRequirements, wants: &[vk::MemoryPropertyFlags]) -> R<(vk::DeviceMemory, vk::MemoryPropertyFlags)> {
        for w in wants { for i in 0..self.mem.memory_type_count {
            let fl = self.mem.memory_types[i as usize].property_flags;
            if req.memory_type_bits & (1 << i) != 0 && fl.contains(*w) {
                if let Ok(m) = unsafe { self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(i).push_next(&mut vk::MemoryAllocateFlagsInfo::default().flags(if self.mesh.is_some() { vk::MemoryAllocateFlags::DEVICE_ADDRESS } else { vk::MemoryAllocateFlags::empty() })), None) } { return Ok((m, fl)) }
            }
        } }
        Err("out of GPU memory".into())
    }
    /// Device-local memory for images placed by the caller.
    pub fn image_memory(&self, size: u64, bits: u32) -> R<vk::DeviceMemory> { Ok(self.alloc(vk::MemoryRequirements { size, alignment: 0, memory_type_bits: bits }, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])?.0) }
    pub fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, wants: &[vk::MemoryPropertyFlags]) -> R<Buf> { unsafe {
        let size = size.max(256);
        let bda = self.mesh.is_some();
        let usage = if bda { usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS } else { usage };
        let raw = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)?;
        let (mem, fl) = self.alloc(self.dev.get_buffer_memory_requirements(raw), wants)?;
        self.dev.bind_buffer_memory(raw, mem, 0)?;
        let ptr = if fl.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) && wants[0].contains(vk::MemoryPropertyFlags::HOST_VISIBLE) { self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8 } else { std::ptr::null_mut() };
        let addr = if bda { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(raw)) } else { 0 };
        Ok(Buf { raw, mem, size, ptr, addr, shared: None })
    } }
    /// A device-local buffer whose memory other APIs can import. The caller of the handle owns it.
    pub fn buffer_shared(&self, size: u64, usage: vk::BufferUsageFlags) -> R<Buf> { unsafe {
        if !self.can_share { return Err("this driver cannot share GPU memory with other APIs".into()) }
        let kind = if cfg!(windows) { vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32 } else { vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD };
        let size = size.max(256); let mut eb = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
        let raw = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS).push_next(&mut eb), None)?;
        let req = self.dev.get_buffer_memory_requirements(raw); let i = (0..self.mem.memory_type_count).find(|i| req.memory_type_bits & (1 << i) != 0 && self.mem.memory_types[*i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)).ok_or("no memory type for shared buffers")?;
        let mut ex = vk::ExportMemoryAllocateInfo::default().handle_types(kind); let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mem = self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(i).push_next(&mut ex).push_next(&mut fl), None)?; self.dev.bind_buffer_memory(raw, mem, 0)?;
        let addr = self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(raw));
        #[cfg(windows)] let h = ash::khr::external_memory_win32::Device::new(&self.inst, &self.dev).get_memory_win32_handle(&vk::MemoryGetWin32HandleInfoKHR::default().memory(mem).handle_type(kind))? as isize;
        #[cfg(not(windows))] let h = ash::khr::external_memory_fd::Device::new(&self.inst, &self.dev).get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(mem).handle_type(kind))? as isize;
        Ok(Buf { raw, mem, size, ptr: std::ptr::null_mut(), addr, shared: Some((h, req.size)) })
    } }
    pub fn free(&self, b: &Buf) { unsafe { self.dev.destroy_buffer(b.raw, None); self.dev.free_memory(b.mem, None) } }
    pub fn image(&self, w: u32, h: u32, f: vk::Format, usage: vk::ImageUsageFlags, asp: vk::ImageAspectFlags) -> R<Img> { self.image_mips(w, h, 1, f, usage, asp) }
    pub fn image_mips(&self, w: u32, h: u32, mips: u32, f: vk::Format, usage: vk::ImageUsageFlags, asp: vk::ImageAspectFlags) -> R<(vk::Image, vk::DeviceMemory, vk::ImageView)> { unsafe {
        let ci = vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(f).extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(mips).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(usage | vk::ImageUsageFlags::SAMPLED);
        let img = self.dev.create_image(&ci, None)?;
        let (m, _) = self.alloc(self.dev.get_image_memory_requirements(img), &[vk::MemoryPropertyFlags::DEVICE_LOCAL])?;
        self.dev.bind_image_memory(img, m, 0)?;
        let v = self.dev.create_image_view(&vk::ImageViewCreateInfo::default().image(img).view_type(vk::ImageViewType::TYPE_2D).format(f).subresource_range(vk::ImageSubresourceRange { level_count: mips, ..range(asp) }), None)?;
        Ok((img, m, v))
    } }
    pub fn shader(&self, spv: &[u8]) -> R<vk::ShaderModule> { Ok(unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&ash::util::read_spv(&mut std::io::Cursor::new(spv))?), None)? }) }
}
pub type Img = (vk::Image, vk::DeviceMemory, vk::ImageView);
impl Drop for Gpu { fn drop(&mut self) { unsafe {
    self.dev.destroy_command_pool(self.pool, None); self.dev.destroy_device(None);
    if let Some((d, m)) = &self.dbg { d.destroy_debug_utils_messenger(*m, None) }
    self.inst.destroy_instance(None);
} } }

pub fn range(a: vk::ImageAspectFlags) -> vk::ImageSubresourceRange { vk::ImageSubresourceRange { aspect_mask: a, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 } }

#[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Pc { first: u32, count: u32, per_world: u32, cap: u32, atlas: [f32; 2], near: f32, small_px: f32, subdiv: u32, cols: u32, view_w: u32, view_h: u32, groups_per_view: u32, group_base: u32 }

#[derive(Clone, Copy, Default)]
pub struct Times { pub cull: f64, pub draw: f64, pub resolve: f64, pub copy: f64, pub gpu: f64 }

pub struct Renderer<'g> {
    g: &'g Gpu, pub cfg: Config, statics: u32, dyn_per_world: u32, pub cols: u32, pub atlas: [u32; 2], pub tris_per_box: u32,
    instances: Buf, materials: Buf, views: Buf, stage: Buf, args: Buf, visible: Buf, index: Buf, groups: Buf, blocks: Buf, gpv: u32,
    out: [Buf; 4], read: [Buf; 4], read_args: Buf,
    vis: (vk::Image, vk::DeviceMemory, vk::ImageView), depth: (vk::Image, vk::DeviceMemory, vk::ImageView),
    dsl: vk::DescriptorSetLayout, dpool: vk::DescriptorPool, set: vk::DescriptorSet, pl: vk::PipelineLayout,
    p_cull: vk::Pipeline, p_scan: [vk::Pipeline; 3], p_emit: vk::Pipeline, p_draw: vk::Pipeline, p_res: vk::Pipeline,
    cb: vk::CommandBuffer, fence: vk::Fence, qp: vk::QueryPool,
}

const C_SRC: vk::AccessFlags2 = vk::AccessFlags2::TRANSFER_READ;
impl<'g> Renderer<'g> {
    pub fn new(g: &'g Gpu, cfg: Config, city: &City) -> R<Self> { unsafe {
        use vk::{BufferUsageFlags as U, MemoryPropertyFlags as M};
        let d = &g.dev;
        let n = cfg.worlds * cfg.cams;
        // Near-square atlas in pixels.
        let cols = (1..=n).min_by_key(|c| { let (w, h) = (c * cfg.w, n.div_ceil(*c) * cfg.h); (w.max(h), w * h) }).unwrap();
        let atlas = [cols * cfg.w, n.div_ceil(cols) * cfg.h];
        let limit = g.inst.get_physical_device_properties(g.pd).limits.max_image_dimension2_d;
        if atlas[0] > limit || atlas[1] > limit { return Err(format!("atlas {atlas:?} exceeds {limit} px").into()) }
        let (statics, dpw) = (city.instances.len() as u32, cfg.actors as u32 * 2);
        let dynamic = (cfg.worlds * dpw) as u64;
        let (local, host) = ([M::DEVICE_LOCAL], [M::HOST_VISIBLE | M::HOST_COHERENT]);
        let cached = [M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED, M::HOST_VISIBLE | M::HOST_COHERENT];
        let st = U::STORAGE_BUFFER | U::TRANSFER_DST;
        let instances = g.buffer((statics as u64 + dynamic) * 64, st, &local)?;
        let mats = materials();
        let mats_b = g.buffer(mats.len() as u64 * 48, st, &local)?;
        let views = g.buffer(n as u64 * 224, st, &local)?;
        let stage = g.buffer(dynamic * 64 + n as u64 * 224, U::TRANSFER_SRC, &host)?;
        let args = g.buffer(20, st | U::INDIRECT_BUFFER | U::TRANSFER_SRC, &local)?;
        let visible = g.buffer(cfg.cap as u64 * 8, U::STORAGE_BUFFER, &local)?;
        let gpv = statics.div_ceil(128) + dpw.div_ceil(128);
        let groups = g.buffer((n * gpv) as u64 * 32, U::STORAGE_BUFFER, &local)?;
        let blocks = g.buffer((n * gpv).div_ceil(256) as u64 * 4, U::STORAGE_BUFFER, &local)?;
        // Unit box as an indexed grid per face; vertices are generated in the shader.
        let s = cfg.subdiv; let mut idx: Vec<u32> = vec![];
        for f in 0..6 { for y in 0..s { for x in 0..s {
            let a = f * (s + 1) * (s + 1) + y * (s + 1) + x; let b = a + s + 1;
            idx.extend([a, a + 1, b + 1, a, b + 1, b]);
        } } }
        let index = g.buffer(idx.len() as u64 * 4, U::INDEX_BUFFER | U::TRANSFER_DST, &local)?;
        let px = n as u64 * cfg.w as u64 * cfg.h as u64;
        let sizes = [px * 3, px * 4, px, px * 4];
        let mk = |u, w: &[M]| -> R<Vec<Buf>> { sizes.iter().map(|s| g.buffer(*s, u, w)).collect() };
        let out: [Buf; 4] = mk(U::STORAGE_BUFFER | U::TRANSFER_SRC, &local)?.try_into().map_err(|_| "out")?;
        let read: [Buf; 4] = mk(U::TRANSFER_DST, &cached)?.try_into().map_err(|_| "read")?;
        let read_args = g.buffer(20, U::TRANSFER_DST, &cached)?;
        let vis = g.image(atlas[0], atlas[1], vk::Format::R32G32_UINT, vk::ImageUsageFlags::COLOR_ATTACHMENT, vk::ImageAspectFlags::COLOR)?;
        let depth = g.image(atlas[0], atlas[1], vk::Format::D32_SFLOAT, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, vk::ImageAspectFlags::DEPTH)?;

        let all = vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let ty = |i| if i == 5 || i == 6 { vk::DescriptorType::SAMPLED_IMAGE } else { vk::DescriptorType::STORAGE_BUFFER };
        let binds: Vec<_> = (0..13).map(|i| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_count(1).descriptor_type(ty(i)).stage_flags(if i < 3 || i == 4 { vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::VERTEX } else { vk::ShaderStageFlags::COMPUTE })).collect();
        let dsl = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None)?;
        let sz = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 11 }, vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 2 }];
        let dpool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sz), None)?;
        let dsls = [dsl];
        let set = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&dsls))?[0];
        for (i, b) in [(0, &instances), (1, &mats_b), (2, &views), (3, &args), (4, &visible), (7, &out[0]), (8, &out[1]), (9, &out[2]), (10, &out[3]), (11, &groups), (12, &blocks)] {
            let bi = [vk::DescriptorBufferInfo { buffer: b.raw, offset: 0, range: vk::WHOLE_SIZE }];
            d.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi)], &[]);
        }
        for (i, v) in [(5, vis.2), (6, depth.2)] {
            let ii = [vk::DescriptorImageInfo { image_view: v, image_layout: vk::ImageLayout::READ_ONLY_OPTIMAL, sampler: vk::Sampler::null() }];
            d.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&ii)], &[]);
        }
        let pcr = [vk::PushConstantRange { stage_flags: all, offset: 0, size: size_of::<Pc>() as u32 }];
        let pl = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None)?;
        let main = c"main";
        let comp = |spv: &[u8], step: u32| -> R<vk::Pipeline> {
            let m = g.shader(spv)?;
            let (e, data) = ([vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 }], step.to_ne_bytes());
            let sp = vk::SpecializationInfo::default().map_entries(&e).data(&data);
            let ci = vk::ComputePipelineCreateInfo::default().layout(pl).stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(main).specialization_info(&sp));
            let p = d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|e| e.1)?[0]; d.destroy_shader_module(m, None); Ok(p)
        };
        let (p_cull, p_emit, p_res) = (comp(include_bytes!("../shaders/cull.comp.spv"), 0)?, comp(include_bytes!("../shaders/emit.comp.spv"), 0)?, comp(include_bytes!("../shaders/resolve.comp.spv"), 0)?);
        let scan = |s| comp(include_bytes!("../shaders/scan.comp.spv"), s);
        let p_scan = [scan(0)?, scan(1)?, scan(2)?];
        let (vs, fs) = (g.shader(include_bytes!("../shaders/box.vert.spv"))?, g.shader(include_bytes!("../shaders/vis.frag.spv"))?);
        let stages = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(main), vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(main)];
        let vp = [vk::Viewport { x: 0.0, y: 0.0, width: atlas[0] as f32, height: atlas[1] as f32, min_depth: 0.0, max_depth: 1.0 }];
        let sc = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: atlas[0], height: atlas[1] } }];
        let (vi, ia) = (vk::PipelineVertexInputStateCreateInfo::default(), vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST));
        let vps = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().cull_mode(vk::CullModeFlags::BACK).front_face(vk::FrontFace::COUNTER_CLOCKWISE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::GREATER);
        let ba = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::R | vk::ColorComponentFlags::G)];
        let cbs = vk::PipelineColorBlendStateCreateInfo::default().attachments(&ba);
        let fmts = [vk::Format::R32G32_UINT];
        let mut rend = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts).depth_attachment_format(vk::Format::D32_SFLOAT);
        let gci = vk::GraphicsPipelineCreateInfo::default().stages(&stages).vertex_input_state(&vi).input_assembly_state(&ia).viewport_state(&vps).rasterization_state(&rs).multisample_state(&ms).depth_stencil_state(&ds).color_blend_state(&cbs).layout(pl).push_next(&mut rend);
        let p_draw = d.create_graphics_pipelines(vk::PipelineCache::null(), &[gci], None).map_err(|e| e.1)?[0];
        d.destroy_shader_module(vs, None); d.destroy_shader_module(fs, None);
        let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(g.pool).command_buffer_count(1))?[0];
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        let qp = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(5), None)?;

        // Static data goes up once.
        let up = g.buffer(statics as u64 * 64 + mats_b.size + index.size, U::TRANSFER_SRC, &host)?;
        let (o1, o2) = (statics as u64 * 64, statics as u64 * 64 + mats_b.size);
        up.slice::<u8>(o1 as usize).copy_from_slice(bytemuck::cast_slice(&city.instances));
        let all8 = up.slice::<u8>(up.size as usize);
        all8[o1 as usize..][..mats.len() * 48].copy_from_slice(bytemuck::cast_slice(&mats));
        all8[o2 as usize..][..idx.len() * 4].copy_from_slice(bytemuck::cast_slice(&idx));
        let me = Renderer { g, statics, dyn_per_world: dpw, cols, atlas, tris_per_box: 12 * s * s, instances, materials: mats_b, views, stage, args, visible, index, groups, blocks, gpv, out, read, read_args, vis, depth, dsl, dpool, set, pl, p_cull, p_scan, p_emit, p_draw, p_res, cb, fence, qp, cfg };
        me.begin()?;
        for (dst, off, size) in [(&me.instances, 0, o1), (&me.materials, o1, mats.len() as u64 * 48), (&me.index, o2, idx.len() as u64 * 4)] {
            d.cmd_copy_buffer(cb, up.raw, dst.raw, &[vk::BufferCopy { src_offset: off, dst_offset: 0, size }]);
        }
        me.submit()?;
        g.free(&up);
        Ok(me)
    } }
    unsafe fn begin(&self) -> R<()> { self.g.dev.begin_command_buffer(self.cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?; Ok(()) }
    unsafe fn submit(&self) -> R<()> {
        let d = &self.g.dev;
        d.end_command_buffer(self.cb)?;
        let c = [vk::CommandBufferSubmitInfo::default().command_buffer(self.cb)];
        d.queue_submit2(self.g.q, &[vk::SubmitInfo2::default().command_buffer_infos(&c)], self.fence)?;
        d.wait_for_fences(&[self.fence], true, 20_000_000_000)?; d.reset_fences(&[self.fence])?; Ok(())
    }
    unsafe fn barrier(&self, s0: vk::PipelineStageFlags2, a0: vk::AccessFlags2, s1: vk::PipelineStageFlags2, a1: vk::AccessFlags2) {
        let m = [vk::MemoryBarrier2 { src_stage_mask: s0, src_access_mask: a0, dst_stage_mask: s1, dst_access_mask: a1, ..Default::default() }];
        self.g.dev.cmd_pipeline_barrier2(self.cb, &vk::DependencyInfo::default().memory_barriers(&m));
    }
    pub fn view_count(&self) -> usize { (self.cfg.worlds * self.cfg.cams) as usize }
    pub fn dynamic(&self) -> &mut [Instance] { self.stage.slice((self.cfg.worlds * self.dyn_per_world) as usize) }
    pub fn views(&self) -> &mut [View] {
        let off = (self.cfg.worlds * self.dyn_per_world) as usize * 64;
        bytemuck::cast_slice_mut(&mut self.stage.slice::<u8>(self.stage.size as usize)[off..off + self.view_count() * 224])
    }
    pub fn rgb(&self) -> &[u8] { self.read[0].slice(self.read[0].size as usize) }
    pub fn depth(&self) -> &[f32] { self.read[1].slice(self.read[1].size as usize / 4) }
    pub fn semantic(&self) -> &[u8] { self.read[2].slice(self.read[2].size as usize) }
    pub fn instance(&self) -> &[u32] { self.read[3].slice(self.read[3].size as usize / 4) }

    /// Renders every view of every world. Blocks until the outputs are ready.
    pub fn render(&self, readback: bool) -> R<(Times, u32)> { unsafe {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let (d, cb, c) = (&self.g.dev, self.cb, &self.cfg);
        let all = vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let n = self.view_count() as u32;
        self.begin()?;
        d.cmd_reset_query_pool(cb, self.qp, 0, 5);
        let stamp = |i, s| d.cmd_write_timestamp2(cb, s, self.qp, i);
        stamp(0, S::TOP_OF_PIPE);
        let dynb = (c.worlds * self.dyn_per_world) as u64 * 64;
        if dynb > 0 { d.cmd_copy_buffer(cb, self.stage.raw, self.instances.raw, &[vk::BufferCopy { src_offset: 0, dst_offset: self.statics as u64 * 64, size: dynb }]) }
        d.cmd_copy_buffer(cb, self.stage.raw, self.views.raw, &[vk::BufferCopy { src_offset: dynb, dst_offset: 0, size: n as u64 * 224 }]);
        d.cmd_update_buffer(cb, self.args.raw, 0, bytemuck::cast_slice(&[self.tris_per_box * 3, 0u32, 0, 0, 0]));
        self.barrier(S::ALL_TRANSFER, A::TRANSFER_WRITE, S::COMPUTE_SHADER | S::VERTEX_SHADER, A::SHADER_READ | A::SHADER_WRITE);
        let mut pc = Pc { groups_per_view: self.gpv, group_base: 0, first: 0, count: self.statics, per_world: 0, cap: c.cap, atlas: [self.atlas[0] as f32, self.atlas[1] as f32], near: NEAR, small_px: c.small_px, subdiv: c.subdiv, cols: self.cols, view_w: c.w, view_h: c.h };
        for bp in [vk::PipelineBindPoint::COMPUTE, vk::PipelineBindPoint::GRAPHICS] { d.cmd_bind_descriptor_sets(cb, bp, self.pl, 0, &[self.set], &[]) }
        // Cull, prefix sum, emit: see the shader headers.
        let cc = || self.barrier(S::COMPUTE_SHADER, A::SHADER_WRITE, S::COMPUTE_SHADER, A::SHADER_READ | A::SHADER_WRITE);
        let gs = self.statics.div_ceil(128);
        let boxes = |p: vk::Pipeline| {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
            for (first, count, per_world, group_base) in [(0, self.statics, 0, 0), (self.statics, self.dyn_per_world, self.dyn_per_world, gs)] {
                if count == 0 { continue }
                d.cmd_push_constants(cb, self.pl, all, 0, bytemuck::bytes_of(&Pc { first, count, per_world, group_base, ..pc }));
                d.cmd_dispatch(cb, count.div_ceil(128), n, 1);
            }
        };
        boxes(self.p_cull);
        cc();
        let ng = n * self.gpv;
        d.cmd_push_constants(cb, self.pl, all, 0, bytemuck::bytes_of(&Pc { count: ng, ..pc }));
        for (i, p) in self.p_scan.iter().enumerate() {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, *p);
            d.cmd_dispatch(cb, if i == 1 { 1 } else { ng.div_ceil(256).div_ceil(64) }, 1, 1);
            cc();
        }
        boxes(self.p_emit);
        self.barrier(S::COMPUTE_SHADER, A::SHADER_WRITE, S::DRAW_INDIRECT | S::VERTEX_SHADER, A::INDIRECT_COMMAND_READ | A::SHADER_READ);
        stamp(1, S::ALL_COMMANDS);
        let (ca, da) = (range(vk::ImageAspectFlags::COLOR), range(vk::ImageAspectFlags::DEPTH));
        let ib = |i, r, s0, a0, s1, a1, l0, l1| vk::ImageMemoryBarrier2 { image: i, subresource_range: r, src_stage_mask: s0, src_access_mask: a0, dst_stage_mask: s1, dst_access_mask: a1, old_layout: l0, new_layout: l1, ..Default::default() };
        let ds = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
        let da_w = A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_READ;
        let (un, at, ro) = (vk::ImageLayout::UNDEFINED, vk::ImageLayout::ATTACHMENT_OPTIMAL, vk::ImageLayout::READ_ONLY_OPTIMAL);
        let b = [ib(self.vis.0, ca, S::COMPUTE_SHADER, A::empty(), S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE, un, at), ib(self.depth.0, da, S::COMPUTE_SHADER, A::empty(), ds, da_w, un, at)];
        d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b));
        let ca_i = [vk::RenderingAttachmentInfo::default().image_view(self.vis.2).image_layout(at).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { color: vk::ClearColorValue { uint32: [u32::MAX; 4] } })];
        let da_i = vk::RenderingAttachmentInfo::default().image_view(self.depth.2).image_layout(at).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } });
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: self.atlas[0], height: self.atlas[1] } };
        d.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca_i).depth_attachment(&da_i));
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.p_draw);
        d.cmd_bind_index_buffer(cb, self.index.raw, 0, vk::IndexType::UINT32);
        d.cmd_draw_indexed_indirect(cb, self.args.raw, 0, 1, 20);
        d.cmd_end_rendering(cb);
        let b = [ib(self.vis.0, ca, S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE, S::COMPUTE_SHADER, A::SHADER_READ, at, ro), ib(self.depth.0, da, ds, da_w, S::COMPUTE_SHADER, A::SHADER_READ, at, ro)];
        d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b));
        stamp(2, S::ALL_COMMANDS);
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.p_res);
        pc.count = n;
        d.cmd_push_constants(cb, self.pl, all, 0, bytemuck::bytes_of(&pc));
        d.cmd_dispatch(cb, self.atlas[0].div_ceil(8), self.atlas[1].div_ceil(8), 1);
        self.barrier(S::COMPUTE_SHADER, A::SHADER_WRITE, S::ALL_TRANSFER, C_SRC);
        stamp(3, S::ALL_COMMANDS);
        d.cmd_copy_buffer(cb, self.args.raw, self.read_args.raw, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 20 }]);
        if readback { for (o, r) in self.out.iter().zip(&self.read) { d.cmd_copy_buffer(cb, o.raw, r.raw, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: o.size }]) } }
        self.barrier(S::ALL_TRANSFER, A::TRANSFER_WRITE, S::HOST, A::HOST_READ);
        stamp(4, S::ALL_COMMANDS);
        self.submit()?;
        let mut t = [0u64; 5];
        d.get_query_pool_results(self.qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
        let ms = |a: usize, b: usize| t[b].wrapping_sub(t[a]) as f64 * self.g.period as f64 * 1e-6;
        Ok((Times { cull: ms(0, 1), draw: ms(1, 2), resolve: ms(2, 3), copy: ms(3, 4), gpu: ms(0, 4) }, self.read_args.slice::<u32>(5)[1]))
    } }
}
impl Drop for Renderer<'_> { fn drop(&mut self) { unsafe {
    let d = &self.g.dev; let _ = d.device_wait_idle();
    for b in [&self.instances, &self.materials, &self.views, &self.stage, &self.args, &self.visible, &self.index, &self.groups, &self.blocks, &self.read_args].into_iter().chain(&self.out).chain(&self.read) { self.g.free(b) }
    for i in [&self.vis, &self.depth] { d.destroy_image_view(i.2, None); d.destroy_image(i.0, None); d.free_memory(i.1, None) }
    for p in [self.p_cull, self.p_emit, self.p_draw, self.p_res].into_iter().chain(self.p_scan) { d.destroy_pipeline(p, None) }
    d.destroy_pipeline_layout(self.pl, None); d.destroy_descriptor_pool(self.dpool, None); d.destroy_descriptor_set_layout(self.dsl, None);
    d.destroy_query_pool(self.qp, None); d.destroy_fence(self.fence, None); d.free_command_buffers(self.g.pool, &[self.cb]);
} } }
