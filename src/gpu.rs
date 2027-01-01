//! The Vulkan 1.3 device: choosing it, its memory, buffers, images and shaders.
use ash::{ext, khr, vk, Device, Entry, Instance as VkInstance};
use std::ffi::{c_void, CStr, CString};

pub type R<T> = Result<T, Box<dyn std::error::Error>>;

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

/// The card to draw with, by its UUID, where the machine has several. A card that Vulkan does not know changes nothing.
pub static WANTED: std::sync::Mutex<Option<[u8; 16]>> = std::sync::Mutex::new(None);

impl Gpu {
    /// With mesh shaders, buffer addresses and bindless textures.
    pub fn new(validate: bool) -> R<Gpu> { unsafe {
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let layer = CString::new("VK_LAYER_KHRONOS_validation")?;
        let (mut layers, mut exts) = (vec![], vec![]);
        if validate { layers.push(layer.as_ptr()); exts.push(ext::debug_utils::NAME.as_ptr()) }
        let info = vk::InstanceCreateInfo::default().application_info(&app).enabled_layer_names(&layers).enabled_extension_names(&exts);
        let able = |i: &VkInstance| i.enumerate_physical_devices().is_ok_and(|d| d.iter().any(|p| i.get_physical_device_properties(*p).api_version >= vk::API_VERSION_1_3 && i.enumerate_device_extension_properties(*p).is_ok_and(|e| e.iter().any(|e| e.extension_name_as_c_str() == Ok(ext::mesh_shader::NAME)))));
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
        let wanted = *WANTED.lock().unwrap_or_else(|e| e.into_inner());
        let pd = inst.enumerate_physical_devices()?.into_iter().filter(|p| inst.get_physical_device_properties(*p).api_version >= vk::API_VERSION_1_3)
            .min_by_key(|p| { let mut id = vk::PhysicalDeviceIDProperties::default(); inst.get_physical_device_properties2(*p, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut id)); (wanted != Some(id.device_uuid), rank(p)) }).ok_or("no Vulkan 1.3 GPU found")?;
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
        if !have.iter().any(|e| e.extension_name_as_c_str() == Ok(ext::mesh_shader::NAME)) { return Err("this GPU or driver has no VK_EXT_mesh_shader".into()) }
        dexts.push(ext::mesh_shader::NAME.as_ptr());
        let has = |n: &CStr| have.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
        #[cfg(windows)] let share = khr::external_memory_win32::NAME; #[cfg(not(windows))] let share = khr::external_memory_fd::NAME;
        let can_share = has(share); if can_share { dexts.push(share.as_ptr()) }
        let rays = has(khr::acceleration_structure::NAME) && has(khr::ray_query::NAME) && has(khr::deferred_host_operations::NAME);
        if rays { dexts.extend([khr::acceleration_structure::NAME.as_ptr(), khr::ray_query::NAME.as_ptr(), khr::deferred_host_operations::NAME.as_ptr()]) }
        let (mut fa, mut fr) = (vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true), vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true));
        let sf = inst.get_physical_device_features(pd); let sparse = sf.sparse_binding != 0 && sf.sparse_residency_image2_d != 0 && inst.get_physical_device_queue_family_properties(pd)[fam as usize].queue_flags.contains(vk::QueueFlags::SPARSE_BINDING);
        let f = vk::PhysicalDeviceFeatures::default().shader_clip_distance(true).depth_clamp(true).sampler_anisotropy(true).texture_compression_bc(true).shader_int64(true).multi_draw_indirect(true).sparse_binding(sparse).sparse_residency_image2_d(sparse);
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().storage_buffer8_bit_access(true).shader_int8(true)
            .buffer_device_address(true).scalar_block_layout(true).descriptor_indexing(true).runtime_descriptor_array(true).shader_sampled_image_array_non_uniform_indexing(true).descriptor_binding_partially_bound(true);
        let mut fm = vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true).dynamic_rendering(true).maintenance4(true).shader_demote_to_helper_invocation(true);
        let nq = inst.get_physical_device_queue_family_properties(pd)[fam as usize].queue_count.min(if sparse { 2 } else { 1 }); let qi = [vk::DeviceQueueCreateInfo::default().queue_family_index(fam).queue_priorities(&[1.0, 1.0][..nq as usize])];
        let mut di = vk::DeviceCreateInfo::default().queue_create_infos(&qi).enabled_features(&f).enabled_extension_names(&dexts).push_next(&mut f12).push_next(&mut f13);
        di = di.push_next(&mut fm).push_next(&mut f11); if rays { di = di.push_next(&mut fa).push_next(&mut fr) }
        let dev = inst.create_device(pd, &di, None)?;
        let ray = rays.then(|| khr::acceleration_structure::Device::new(&inst, &dev));
        let mesh = Some(ext::mesh_shader::Device::new(&inst, &dev));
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
