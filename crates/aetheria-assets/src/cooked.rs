use crate::procedural::{RawMesh, RawVertex};

const MAGIC: &[u8; 4] = b"AETH";
const VERSION: u32 = 1;

/// Serialize a `RawMesh` into a compact cooked binary layout for instant zero-parse loading.
pub fn encode_cooked_mesh(mesh: &RawMesh) -> Vec<u8> {
    let v_bytes = bytemuck::cast_slice(&mesh.vertices);
    let i_bytes = bytemuck::cast_slice(&mesh.indices);
    let mut out = Vec::with_capacity(16 + v_bytes.len() + i_bytes.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(mesh.vertices.len() as u32).to_le_bytes());
    out.extend_from_slice(&(mesh.indices.len() as u32).to_le_bytes());
    out.extend_from_slice(v_bytes);
    out.extend_from_slice(i_bytes);
    out
}

/// Deserialize a cooked binary mesh back into GPU-uploadable vertex/index arrays without glTF parsing.
pub fn decode_cooked_mesh(data: &[u8]) -> Result<RawMesh, String> {
    if data.len() < 16 || &data[0..4] != MAGIC {
        return Err("Invalid cooked mesh header".to_string());
    }
    let ver = u32::from_le_bytes(data[4..8].try_into().unwrap());
    if ver != VERSION {
        return Err(format!("Unsupported cooked mesh version: {ver}"));
    }
    let v_count = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let i_count = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let v_len = v_count * std::mem::size_of::<RawVertex>();
    let i_len = i_count * std::mem::size_of::<u32>();
    if data.len() < 16 + v_len + i_len {
        return Err("Truncated cooked mesh payload".to_string());
    }
    let vertices: Vec<RawVertex> = bytemuck::cast_slice(&data[16..16 + v_len]).to_vec();
    let indices: Vec<u32> = bytemuck::cast_slice(&data[16 + v_len..16 + v_len + i_len]).to_vec();
    Ok(RawMesh { vertices, indices })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedural::build_rock;

    #[test]
    fn cooked_mesh_round_trip() {
        let orig = build_rock();
        let bin = encode_cooked_mesh(&orig);
        let decoded = decode_cooked_mesh(&bin).expect("decode cooked");
        assert_eq!(orig.vertices.len(), decoded.vertices.len());
        assert_eq!(orig.indices, decoded.indices);
    }
}
