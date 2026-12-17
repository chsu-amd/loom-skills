"""Emit the five layer layouts and the advance entry for the pinned Q4_K_M tensor table."""

# One digit per layer. A zero denotes the global layers with V shared from K.
V_BITS = "666660446440644640464460446440644640464460666660"
DOWN_BITS = "666666446446446446446446446446446446446446666666"
SWA_TS = '0.9305720329284668'
GLB_TS = '0.9474635124206543'


def q4_bytes(n, k):
    return n * (k // 256) * 144


def q6_bytes(n, k):
    return n * (k // 256) * 210


def linear(kind_type, slot, k, n, src_q8, weight, wty, dst, live, indent='  ', tag='', mode='%mode1'):
    kern = 'gemma4_linear_q4k' if kind_type == 'Q4_K' else 'gemma4_linear_q6k'
    groups = (n + 255) // 256
    return (f'{indent}%g{tag} = index.constant {groups} : index\n'
            f'{indent}%k{tag} = index.constant {k} : index\n'
            f'{indent}%n{tag} = index.constant {n} : index\n'
            + (f'{indent}kernel.launch @{kern}[{live}, %g{tag}](%slot{slot}, {mode}, %k{tag}, %n{tag}, %d_origin, %epoch, {src_q8}, {weight}, {dst}) : [index, index](index, index, index, index, offset, buffer, buffer, {wty}, buffer)\n' if kind_type == 'Q4_K' else
             f'{indent}kernel.launch @{kern}[{live}, %g{tag}](%slot{slot}, %k{tag}, %n{tag}, %d_origin, %epoch, {src_q8}, {weight}, {dst}) : [index, index](index, index, index, offset, buffer, buffer, {wty}, buffer)\n'))


def quant(slot, k, src, live, tag, indent='  '):
    return (f'{indent}%qb{tag} = index.constant {k // 256} : index\n'
            f'{indent}%qk{tag} = index.constant {k} : index\n'
            f'{indent}kernel.launch @gemma4_quantize_q8k[{live}, %qb{tag}](%slot{slot}, %qk{tag}, %d_origin, %epoch, {src}, %q8) : [index, index](index, index, offset, buffer, buffer, buffer)\n')


def commands():
    variants = {}
    layers = []
    for i, (v, down) in enumerate(zip(V_BITS, DOWN_BITS)):
        glob = v == '0'
        vt = None if glob else f'Q{v}_K'
        dt = f'Q{down}_K'
        key = (glob, vt, dt)
        name = 'gemma4_layer_' + ('global' if glob else 'swa_v' + v) + '_d' + down
        variants[key] = name
        layers.append((i, name))
    # Reuse one command per projection layout. The layer index selects weights.
    K = []
    for (glob, vt, dt), name in variants.items():
        D = 512 if glob else 256
        nkv = 1 if glob else 8
        QN = 16 * D
        KN = nkv * D
        ts = GLB_TS if glob else SWA_TS
        s = []
        s.append(f'command.def target(@device) @{name}(%layer: index, %live: index, %ffn_gemm: index) launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %rows: buffer, %state: buffer, %factors: buffer, %xn: buffer, %q8: buffer, %qp: buffer, %kp: buffer, %vp: buffer, %qr: buffer, %ao: buffer, %op: buffer, %gate: buffer, %up: buffer, %act: buffer, %ffo: buffer) where [range(%layer, 0, 47), range(%live, 1, 512), range(%ffn_gemm, 0, 1)] {{')
        s.append('  %slot0 = index.constant 0 : index')
        s.append('  %mode0 = index.constant 0 : index')
        s.append('  %mode1 = index.constant 1 : index')
        s.append('  %mode2 = index.constant 2 : index')
        s.append('  %d_origin = index.constant 7864320 : offset')
        s.append('  %epsilon = scalar.constant 9.9999999747524271e-07 : f32')
        s.append(f'  %theta_scale = scalar.constant {ts} : f32')
        s.append(f'  %head_dim = index.constant {D} : index')
        s.append(f'  %kv_heads = index.constant {nkv} : index')
        s.append(f'  %is_global = index.constant {1 if glob else 0} : index')
        s.append(f'  %sliding = index.constant {0 if glob else 1} : index')
        s.append('  %c2 = index.constant 2 : index')
        s.append('  %c1 = index.constant 1 : index')
        s.append('  %plane = index.mul %layer, %c2 : index')
        qb = q4_bytes(QN, 3840)
        kb = q4_bytes(KN, 3840)
        ob = q4_bytes(3840, QN)
        s.append(f'  %w_attn_norm = command.parameter %parameters, "blk.{{}}.attn_norm.weight"[%layer] : view<3840xf32>')
        s.append(f'  %w_q = command.parameter %parameters, "blk.{{}}.attn_q.weight"[%layer] : view<{qb}xi8>')
        s.append(f'  %w_k = command.parameter %parameters, "blk.{{}}.attn_k.weight"[%layer] : view<{kb}xi8>')
        if not glob:
            vb = (q4_bytes if vt == 'Q4_K' else q6_bytes)(KN, 3840)
            s.append(f'  %w_v = command.parameter %parameters, "blk.{{}}.attn_v.weight"[%layer] : view<{vb}xi8>')
        s.append(f'  %w_q_norm = command.parameter %parameters, "blk.{{}}.attn_q_norm.weight"[%layer] : view<{D}xf32>')
        s.append(f'  %w_k_norm = command.parameter %parameters, "blk.{{}}.attn_k_norm.weight"[%layer] : view<{D}xf32>')
        s.append(f'  %w_o = command.parameter %parameters, "blk.{{}}.attn_output.weight"[%layer] : view<{ob}xi8>')
        s.append(f'  %w_post_attn = command.parameter %parameters, "blk.{{}}.post_attention_norm.weight"[%layer] : view<3840xf32>')
        s.append(f'  %w_ffn_norm = command.parameter %parameters, "blk.{{}}.ffn_norm.weight"[%layer] : view<3840xf32>')
        gb = q4_bytes(15360, 3840)
        db = (q4_bytes if dt == 'Q4_K' else q6_bytes)(3840, 15360)
        s.append(f'  %w_gate = command.parameter %parameters, "blk.{{}}.ffn_gate.weight"[%layer] : view<{gb}xi8>')
        s.append(f'  %w_up = command.parameter %parameters, "blk.{{}}.ffn_up.weight"[%layer] : view<{gb}xi8>')
        s.append(f'  %w_down = command.parameter %parameters, "blk.{{}}.ffn_down.weight"[%layer] : view<{db}xi8>')
        s.append(f'  %w_post_ffw = command.parameter %parameters, "blk.{{}}.post_ffw_norm.weight"[%layer] : view<3840xf32>')
        s.append(f'  %w_scale = command.parameter %parameters, "blk.{{}}.layer_output_scale.weight"[%layer] : view<1xf32>')
        body = []
        body.append('  kernel.launch @gemma4_rmsnorm[%live](%mode0, %epoch, %epsilon, %residual, %w_attn_norm, %xn, %w_scale) : [index](index, buffer, f32, buffer, view<3840xf32>, buffer, view<1xf32>)\n')
        body.append(quant(0, 3840, '%xn', '%live', 'a'))
        body.append(linear('Q4_K', 0, 3840, QN, '%q8', '%w_q', f'view<{qb}xi8>', '%qp', '%live', tag='q'))
        body.append(linear('Q4_K', 0, 3840, KN, '%q8', '%w_k', f'view<{kb}xi8>', '%kp', '%live', tag='k'))
        if not glob:
            body.append(linear(vt, 0, 3840, KN, '%q8', '%w_v', f'view<{vb}xi8>', '%vp', '%live', tag='v'))
        body.append(f'  kernel.launch @gemma4_query_prepare[%live](%head_dim, %theta_scale, %is_global, %epoch, %epsilon, %qp, %w_q_norm, %factors, %qr) : [index](index, f32, index, buffer, f32, buffer, view<{D}xf32>, buffer, buffer)\n')
        body.append(f'  kernel.launch @gemma4_kv_prepare[%live, %kv_heads](%head_dim, %kv_heads, %theta_scale, %is_global, %plane, %epoch, %rows, %epsilon, %kp, %vp, %w_k_norm, %factors, %state) : [index, index](index, index, f32, index, index, buffer, buffer, f32, buffer, buffer, view<{D}xf32>, buffer, buffer)\n')
        body.append('  kernel.launch @gemma4_attention_f32[%live](%head_dim, %kv_heads, %sliding, %plane, %epoch, %rows, %qr, %state, %ao) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer)\n')
        body.append(quant(0, QN, '%ao', '%live', 'o'))
        body.append(linear('Q4_K', 0, QN, 3840, '%q8', '%w_o', f'view<{ob}xi8>', '%op', '%live', tag='o'))
        body.append('  kernel.launch @gemma4_rmsnorm[%live](%mode1, %epoch, %epsilon, %op, %w_post_attn, %residual, %w_scale) : [index](index, buffer, f32, buffer, view<3840xf32>, buffer, view<1xf32>)\n')
        body.append('  kernel.launch @gemma4_rmsnorm[%live](%mode0, %epoch, %epsilon, %residual, %w_ffn_norm, %xn, %w_scale) : [index](index, buffer, f32, buffer, view<3840xf32>, buffer, view<1xf32>)\n')
        body.append(quant(0, 3840, '%xn', '%live', 'f'))
        body.append(linear('Q4_K', 0, 3840, 15360, '%q8', '%w_gate', f'view<{gb}xi8>', '%gate', '%live', tag='g', mode='%ffn_gemm'))
        body.append(linear('Q4_K', 0, 3840, 15360, '%q8', '%w_up', f'view<{gb}xi8>', '%up', '%live', tag='u', mode='%ffn_gemm'))
        body.append('  %geglu_groups = index.constant 60 : index\n  %geglu_width = index.constant 15360 : index\n')
        body.append('  kernel.launch @gemma4_geglu[%live, %geglu_groups](%geglu_width, %epoch, %gate, %up, %act) : [index, index](index, buffer, buffer, buffer, buffer)\n')
        body.append(quant(0, 15360, '%act', '%live', 'd'))
        body.append(linear(dt, 0, 15360, 3840, '%q8', '%w_down', f'view<{db}xi8>', '%ffo', '%live', tag='d', mode='%ffn_gemm'))
        body.append('  kernel.launch @gemma4_rmsnorm[%live](%mode2, %epoch, %epsilon, %ffo, %w_post_ffw, %residual, %w_scale) : [index](index, buffer, f32, buffer, view<3840xf32>, buffer, view<1xf32>)\n')
        s.append(''.join(body).rstrip('\n'))
        s.append('  command.return')
        s.append('}')
        K.append('\n'.join(s) + '\n')
    r = []
    r.append('command.def public target(@device) @llm_advance() launch(%parameters: buffer, %reserved: buffer, %epoch: buffer, %rows: buffer, %state: buffer, %input_tokens: buffer, %output_tokens: buffer) {')
    r.append('''  %capacity = config.get @llm.tokens : index
      %spans = config.get @llm.spans : index
      %live = index.assume %capacity [range(%capacity, 1, 512)] : index
      %f4 = index.constant 4 : offset
      %w3840 = index.constant 3840 : index
      %w8192 = index.constant 8192 : index
      %w2048 = index.constant 2048 : index
      %w15360 = index.constant 15360 : index
      %hidden_elems = index.mul %capacity, %w3840 : index
      %hidden_bytes = index.scale %hidden_elems, %f4 : index, offset -> offset
      %wide_elems = index.mul %capacity, %w8192 : index
      %wide_bytes = index.scale %wide_elems, %f4 : index, offset -> offset
      %kv_elems = index.mul %capacity, %w2048 : index
      %kv_bytes = index.scale %kv_elems, %f4 : index, offset -> offset
      %ffn_elems = index.mul %capacity, %w15360 : index
      %ffn_bytes = index.scale %ffn_elems, %f4 : index, offset -> offset
      %q8_bytes = index.constant 7987200 : offset
      %residual = buffer.alloca<global> align(256) %hidden_bytes : buffer
      %xn = buffer.alloca<global> align(256) %hidden_bytes : buffer
      %q8 = buffer.alloca<global> align(256) %q8_bytes : buffer
      %qp = buffer.alloca<global> align(256) %wide_bytes : buffer
      %kp = buffer.alloca<global> align(256) %kv_bytes : buffer
      %vp = buffer.alloca<global> align(256) %kv_bytes : buffer
      %qr = buffer.alloca<global> align(256) %wide_bytes : buffer
      %ao = buffer.alloca<global> align(256) %wide_bytes : buffer
      %op = buffer.alloca<global> align(256) %hidden_bytes : buffer
      %gate = buffer.alloca<global> align(256) %ffn_bytes : buffer
      %up = buffer.alloca<global> align(256) %ffn_bytes : buffer
      %act = buffer.alloca<global> align(256) %ffn_bytes : buffer
      %ffo = buffer.alloca<global> align(256) %hidden_bytes : buffer
      %factors = command.parameter %parameters, "rope_freqs.weight" : view<256xf32>
      %embedding = command.parameter %parameters, "token_embd.weight" : view<566231040xi8>
      kernel.launch @gemma4_embed[%live](%capacity, %epoch, %input_tokens, %embedding, %residual) : [index](index, buffer, buffer, view<566231040xi8>, buffer)''')
    # The final FFN consumes the selected row in the CPU decode graph.
    for L, name in layers:
        r.append(f'  %layer{L} = index.constant {L} : index')
        r.append(f'  %ffn{L} = index.constant {0 if L == 47 else 1} : index')
        r.append(f'  command.launch @{name}[%layer{L}, %live, %ffn{L}](%parameters, %residual, %epoch, %rows, %state, %factors, %xn, %q8, %qp, %kp, %vp, %qr, %ao, %op, %gate, %up, %act, %ffo) : [index, index, index](buffer, buffer, buffer, buffer, buffer, view<256xf32>, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)')
    r.append('''  %epsilon = scalar.constant 9.9999999747524271e-07 : f32
      %output_norm = command.parameter %parameters, "output_norm.weight" : view<3840xf32>
      %out_rows = index.assume %spans [range(%spans, 1, 512)] : index
      %normalized_elems = index.mul %spans, %w3840 : index
      %normalized_bytes = index.scale %normalized_elems, %f4 : index, offset -> offset
      %normalized = buffer.alloca<global> align(256) %normalized_bytes : buffer
      %vocabulary = index.constant 262144 : index
      %logit_elems = index.mul %spans, %vocabulary : index
      %logit_bytes = index.scale %logit_elems, %f4 : index, offset -> offset
      %logits = buffer.alloca<global> align(256) %logit_bytes : buffer
        kernel.launch @gemma4_output_normalize[%out_rows](%epoch, %epsilon, %residual, %output_norm, %normalized) : [index](buffer, f32, buffer, view<3840xf32>, buffer)
        %slot2 = index.constant 2 : index
        %d_origin = index.constant 7864320 : offset
        %blocks = index.constant 15 : index
        kernel.launch @gemma4_quantize_q8k[%out_rows, %blocks](%slot2, %w3840, %d_origin, %epoch, %normalized, %q8) : [index, index](index, index, offset, buffer, buffer, buffer)
        %head_groups = index.constant 1024 : index
        %gemv = index.constant 0 : index
        kernel.launch @gemma4_linear_q4k[%out_rows, %head_groups](%slot2, %gemv, %w3840, %vocabulary, %d_origin, %epoch, %q8, %embedding, %logits) : [index, index](index, index, index, index, offset, buffer, buffer, view<566231040xi8>, buffer)
      %partial_bytes = index.constant 16384 : offset
      %partial_size = index.scale %spans, %partial_bytes : index, offset -> offset
      %partials = buffer.alloca<global> align(256) %partial_size : buffer
      kernel.launch @g_hist_penalize[%spans](%spans, %capacity, %epoch, %input_tokens, %rows, %state, %logits) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
      kernel.launch @g_head_topk[%spans](%spans, %epoch, %logits, %partials) : [index](index, buffer, buffer, buffer)
      kernel.launch @g_head_select[%spans](%spans, %epoch, %partials, %logits, %output_tokens) : [index](index, buffer, buffer, buffer, buffer)
      // Opt-in logits readback: folded away unless the card config sets llm.logits (default stages are identical without it).
      %logits_on = config.get @llm.logits : i1
      scf.if %logits_on {
        %logit_slots = config.get @llm.logit_slots : index
        kernel.launch @g_logits_export[%spans](%spans, %logit_slots, %epoch, %logits, %output_tokens) : [index](index, index, buffer, buffer, buffer)
      }
      command.return
    }''')
    K.append('\n'.join(r))
    return '\n'.join(K)
