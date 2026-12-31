use crate::Transform3D;

/// Generational arena handle into `SceneTree` (zero Rc/RefCell overhead).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId {
    pub index: u32,
    pub generation: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeKind {
    Empty,
    Mesh,
    InstancedMesh,
    DirectionalLight,
    Camera,
    Character,
    Water,
    LightShaft,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub id: NodeId,
    pub name: String,
    pub kind: NodeKind,
    pub transform: Transform3D,
    pub parent: Option<NodeId>,
    pub children: Vec<NodeId>,
    pub visible: bool,
    pub cast_shadow: bool,
    pub mesh_handle: Option<usize>,
    pub material_handle: Option<usize>,
}

struct Slot {
    generation: u32,
    node: Option<Node>,
}

/// Godot-inspired Scene Tree using contiguous generational storage for cache locality.
pub struct SceneTree {
    slots: Vec<Slot>,
    free_list: Vec<u32>,
    roots: Vec<NodeId>,
}

impl Default for SceneTree {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneTree {
    pub fn new() -> Self {
        Self {
            slots: Vec::with_capacity(256),
            free_list: Vec::new(),
            roots: Vec::new(),
        }
    }

    pub fn spawn(&mut self, name: impl Into<String>, kind: NodeKind, transform: Transform3D) -> NodeId {
        let (index, generation) = if let Some(idx) = self.free_list.pop() {
            let slot = &mut self.slots[idx as usize];
            (idx, slot.generation)
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(Slot {
                generation: 0,
                node: None,
            });
            (idx, 0)
        };
        let id = NodeId { index, generation };
        self.slots[index as usize].node = Some(Node {
            id,
            name: name.into(),
            kind,
            transform,
            parent: None,
            children: Vec::new(),
            visible: true,
            cast_shadow: true,
            mesh_handle: None,
            material_handle: None,
        });
        self.roots.push(id);
        id
    }

    pub fn reparent(&mut self, child_id: NodeId, new_parent: Option<NodeId>) {
        let old_parent = self.get(child_id).and_then(|n| n.parent);
        if old_parent == new_parent {
            return;
        }
        if let Some(pid) = old_parent {
            if let Some(p) = self.get_mut(pid) {
                p.children.retain(|&c| c != child_id);
            }
        } else {
            self.roots.retain(|&r| r != child_id);
        }
        if let Some(c) = self.get_mut(child_id) {
            c.parent = new_parent;
            c.transform.dirty = true;
        }
        if let Some(pid) = new_parent {
            if let Some(p) = self.get_mut(pid) {
                p.children.push(child_id);
            }
        } else {
            self.roots.push(child_id);
        }
    }

    pub fn get(&self, id: NodeId) -> Option<&Node> {
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        slot.node.as_ref()
    }

    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        slot.node.as_mut()
    }

    pub fn find_by_name(&self, name: &str) -> Option<NodeId> {
        self.slots
            .iter()
            .filter_map(|s| s.node.as_ref())
            .find(|n| n.name == name)
            .map(|n| n.id)
    }

    /// Recursively update world matrices from dirty local transforms.
    pub fn propagate_transforms(&mut self) {
        let roots = self.roots.clone();
        for root in roots {
            self.propagate_node(root, glam::Mat4::IDENTITY, false);
        }
    }

    fn propagate_node(&mut self, id: NodeId, parent_world: glam::Mat4, parent_dirty: bool) {
        let (world, children, was_dirty) = {
            let Some(node) = self.get_mut(id) else {
                return;
            };
            let dirty = node.transform.dirty || parent_dirty;
            if dirty {
                node.transform.recompute_local();
                node.transform.world_matrix = parent_world * node.transform.local_matrix;
            }
            (node.transform.world_matrix, node.children.clone(), dirty)
        };
        for child in children {
            self.propagate_node(child, world, was_dirty);
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &Node> {
        self.slots.iter().filter_map(|s| s.node.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn hierarchy_propagates_world_position() {
        let mut tree = SceneTree::new();
        let parent = tree.spawn("Parent", NodeKind::Empty, Transform3D::from_pos(Vec3::new(10.0, 2.0, 0.0)));
        let child = tree.spawn("Child", NodeKind::Mesh, Transform3D::from_pos(Vec3::new(0.0, 3.0, 5.0)));
        tree.reparent(child, Some(parent));
        tree.propagate_transforms();
        let world = tree.get(child).unwrap().transform.world_matrix;
        let pos = world.transform_point3(Vec3::ZERO);
        assert!((pos - Vec3::new(10.0, 5.0, 5.0)).length() < 1e-4);
    }
}
