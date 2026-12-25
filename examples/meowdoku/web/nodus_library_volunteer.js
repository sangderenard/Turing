// Browser endpoint of the existing Nodus Link contract and typed bulk protocol.
// The native library owns work selection. This optional endpoint accepts one
// qualified program and executes its assigned WorkItem using the supplied
// compiled renderer; ordinary CPU video/panorama playback never imports it.
const CONTROL_MAGIC=0x314b4c4e, CONTRACT_MAGIC=0x31434e4e, BULK_MAGIC=0x31424c4e;
const TYPED_MAGIC=0x31595442, WORK_MAGIC=0x314b5257, OUTPUT_MAGIC=0x3154554f;
const MAX_STREAM=256*1024*1024, CHUNK=1024*1024, WINDOW=16*1024*1024;
const view=bytes=>new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
const exactBytes=value=>value instanceof Uint8Array?value:new Uint8Array(value);

class Reader {
  constructor(bytes){this.bytes=bytes;this.view=view(bytes);this.at=0;}
  u32(){const n=this.view.getUint32(this.at,true);this.at+=4;return n;}
  u64(){const n=this.view.getBigUint64(this.at,true);this.at+=8;return n;}
  count(limit){const n=this.u64();if(n>BigInt(limit))throw Error('Nodus record exceeds its extent');return Number(n);}
  blob(){const n=this.count(this.bytes.length-this.at);if(n>this.bytes.length-this.at)throw Error('Truncated Nodus blob');
    const result=this.bytes.subarray(this.at,this.at+n);this.at+=n;return result;}
  tensor(){const dtype=this.u32(),rank=this.u32();if(rank>8)throw Error('Unsupported Nodus tensor rank');
    const shape=Array.from({length:rank},()=>this.u64());return {dtype,shape,bytes:this.blob()};}
}
class Writer {
  constructor(){this.parts=[];this.size=0;}
  push(bytes){this.parts.push(bytes);this.size+=bytes.length;if(this.size>MAX_STREAM)throw Error('Nodus output exceeds stream limit');}
  u32(n){const b=new Uint8Array(4);view(b).setUint32(0,n,true);this.push(b);}
  u64(n){const b=new Uint8Array(8);view(b).setBigUint64(0,BigInt(n),true);this.push(b);}
  blob(bytes){this.u64(bytes.length);this.push(bytes);}
  tensor(t){this.u32(t.dtype);this.u32(t.shape.length);for(const n of t.shape)this.u64(n);this.blob(exactBytes(t.bytes));}
  finish(){const b=new Uint8Array(this.size);let at=0;for(const p of this.parts){b.set(p,at);at+=p.length;}return b;}
}
export function decodeLibraryWork(value) {
  const bytes=exactBytes(value),r=new Reader(bytes);
  if(bytes.length>MAX_STREAM || r.u32()!==WORK_MAGIC)throw Error('Invalid Nodus WorkItem');
  const item={id:r.u64(),definition:r.u64(),card:r.u64(),puts:[],inputs:[],outputs:[]};
  for(let n=r.count(1024);n--;){item.puts.push([r.u64(),r.tensor()]);}
  for(let n=r.count(1024);n--;){item.inputs.push(r.tensor());}
  for(let n=r.count(1024);n--;){item.outputs.push(r.u64());}
  if(r.at!==bytes.length)throw Error('Trailing Nodus WorkItem data');return item;
}
export function encodeLibraryOutputs({id,status,rowOutput,state=[],elapsedMs=0}) {
  if(!Number.isFinite(elapsedMs)||elapsedMs<0)throw Error('Invalid measured browser duration');
  if(!rowOutput||rowOutput.shape.length>8||state.length>1024)throw Error('Invalid Nodus output tensor');
  const writer=new Writer();writer.u32(OUTPUT_MAGIC);writer.u64(id);writer.u64(status);writer.tensor(rowOutput);
  writer.u64(state.length);for(const [address,bytes] of state){writer.u64(address);writer.blob(exactBytes(bytes));}
  writer.u64(Math.round(elapsedMs*1e6));return writer.finish();
}
const emptyOutput={dtype:0,shape:[],bytes:new Uint8Array()};

export class NodusLibraryVolunteer {
  constructor({controlUrl,bulkUrl,controlTicket,bulkTicket,account,program,execute,settings,qualified=false,onReceipt=()=>{},onProgress=()=>{},onClose=()=>{},onError=()=>{},WebSocketClass=globalThis.WebSocket}) {
    if(!WebSocketClass||typeof execute!=='function')throw Error('A qualified browser work program is required');
    Object.assign(this,{account:BigInt(account),program:BigInt(program),execute,onReceipt,onProgress,onClose,onError});
    this.streams=new Map();this.lastIncoming=0n;this.nextStream=0n;this.closed=false;this.active=null;
    this.control=new WebSocketClass(controlUrl);this.bulk=new WebSocketClass(bulkUrl);
    for(const [socket,ticket] of [[this.control,controlTicket],[this.bulk,bulkTicket]]) {
      socket.binaryType='arraybuffer';
      socket.addEventListener('open',()=>{try{
        const data=exactBytes(ticket);if(data.length!==128)throw Error('Invalid native Link ticket');
        socket.send(data);
        if(socket===this.control && qualified) {
          // Existing Link volunteer instruction: definition accepted, status 0.
          const packet=new Uint8Array(256),d=view(packet);d.setUint32(0,CONTROL_MAGIC,true);
          d.setUint16(4,1,true);d.setUint32(12,24,true);d.setBigUint64(16,1n,true);
          d.setBigUint64(24,this.program,true);d.setBigUint64(32,0n,true);socket.send(packet);
        }
        if(socket===this.bulk && settings)this.sendTyped(1,1n,exactBytes(settings)).catch(error=>this.fail(error));
      }catch(error){this.fail(error);}});
      socket.addEventListener('close',()=>this.close());
      socket.addEventListener('error',()=>this.fail(Error('Native volunteer Link closed')));
    }
    this.control.addEventListener('message',event=>{try{this.receiveControl(exactBytes(event.data));}catch(error){this.fail(error);}});
    this.bulk.addEventListener('message',event=>{try{this.receiveBulk(exactBytes(event.data));}catch(error){this.fail(error);}});
  }
  close(){if(this.closed)return;this.closed=true;this.active=null;this.streams.clear();this.control.close();this.bulk.close();this.onClose();}
  fail(error){if(this.closed)return;this.onError(error);this.close();}
  sendContract(kind,loan,value=0n) {
    const frame=new Uint8Array(256),d=view(frame);
    d.setUint32(0,CONTROL_MAGIC,true);d.setUint16(4,5,true);d.setUint32(12,72,true);
    d.setUint32(16,CONTRACT_MAGIC,true);d.setUint32(20,kind,true);
    loan.forEach((word,i)=>d.setBigUint64(24+i*8,word,true));d.setBigUint64(80,value,true);
    this.control.send(frame);
  }
  receiveControl(bytes) {
    const d=view(bytes);
    if(bytes.length!==256||d.getUint32(0,true)!==CONTROL_MAGIC)throw Error('Invalid Nodus control packet');
    if(d.getUint16(4,true)!==5)return;
    if(d.getUint32(12,true)!==72||d.getUint32(16,true)!==CONTRACT_MAGIC)throw Error('Invalid Nodus contract record');
    const kind=d.getUint32(20,true),loan=Array.from({length:7},(_,i)=>d.getBigUint64(24+i*8,true)),value=d.getBigUint64(80,true);
    if(loan[5]!==this.account)return;
    if(kind===1 && !this.active && loan[2]===this.program) {
      this.active={loan,started:false,submitted:false};this.sendContract(2,loan);this.onProgress({stage:'loan',id:loan[0]});
    } else if(kind===4 && this.active?.submitted && loan[4]===this.active.loan[4]) {
      const completed=this.active;this.active=null;this.onReceipt({id:completed.loan[0],accepted:value===1n});
    }
  }
  receiveBulk(bytes) {
    const d=view(bytes);
    if(bytes.length<40||d.getUint32(0,true)!==BULK_MAGIC||d.getUint32(32,true)!==bytes.length-40)throw Error('Invalid Nodus bulk packet');
    const kind=d.getUint16(4,true),id=d.getBigUint64(8,true),offset=d.getBigUint64(16,true),total=d.getBigUint64(24,true),payload=bytes.subarray(40);
    if(kind===1) {
      if(id<=this.lastIncoming||this.streams.size>=16||offset||total>BigInt(MAX_STREAM)||payload.length<16||payload.length>4096||view(payload).getUint32(0,true)!==TYPED_MAGIC)
        throw Error('Invalid Nodus bulk stream descriptor');
      this.lastIncoming=id;
      const typed=view(payload),record={kind:typed.getUint32(4,true),id:typed.getBigUint64(8,true),total,offset:0n,bytes:new Uint8Array(Number(total))};
      this.streams.set(id,record);if(record.kind===7)this.onProgress({stage:'receiving',id:record.id,bytes:0,total:Number(total)});return;
    }
    const stream=this.streams.get(id);if(!stream||stream.total!==total||stream.offset!==offset)throw Error('Mismatched Nodus bulk stream');
    if(kind===2) {
      if(!payload.length||payload.length>CHUNK||offset+BigInt(payload.length)>total)throw Error('Invalid Nodus bulk slice');
      stream.bytes.set(payload,Number(offset));stream.offset+=BigInt(payload.length);
      if(stream.kind===7)this.onProgress({stage:'receiving',id:stream.id,bytes:Number(stream.offset),total:Number(total)});return;
    }
    this.streams.delete(id);
    if(kind===4)return;
    if(kind!==3||offset!==total||payload.length)throw Error('Incomplete Nodus bulk stream');
    if(stream.kind===7)this.runWork(stream.id,stream.bytes).catch(error=>this.fail(error));
  }
  async sendTyped(kind,id,bytes) {
    if(bytes.length>MAX_STREAM)throw Error('Nodus stream exceeds the protocol limit');
    const stream=++this.nextStream,total=BigInt(bytes.length),descriptor=new Uint8Array(16),d=view(descriptor);
    d.setUint32(0,TYPED_MAGIC,true);d.setUint32(4,kind,true);d.setBigUint64(8,id,true);
    const send=async(kind,offset,payload)=>{
      while(!this.closed && this.bulk.bufferedAmount>WINDOW)await new Promise(resolve=>setTimeout(resolve,10));
      if(this.closed||this.bulk.readyState!==1)throw Error('Nodus bulk connection closed');
      const packet=new Uint8Array(40+payload.length),header=view(packet);
      header.setUint32(0,BULK_MAGIC,true);header.setUint16(4,kind,true);header.setBigUint64(8,stream,true);
      header.setBigUint64(16,BigInt(offset),true);header.setBigUint64(24,total,true);header.setUint32(32,payload.length,true);
      packet.set(payload,40);this.bulk.send(packet);
    };
    await send(1,0,descriptor);
    for(let at=0;at<bytes.length;at+=CHUNK)await send(2,at,bytes.subarray(at,at+CHUNK));
    await send(3,bytes.length,new Uint8Array());
  }
  async runWork(id,bytes) {
    const active=this.active;if(!active||active.started||active.loan[0]!==id)throw Error('WorkItem has no accepted native loan');
    const item=decodeLibraryWork(bytes);
    if(item.id!==id||item.definition!==this.program||item.card!==active.loan[1])throw Error('WorkItem differs from its accepted loan');
    active.started=true;this.onProgress({stage:'rendering',id,bytes:bytes.length});
    const start=performance.now();let result,status=0;
    try {result=await this.execute(item);if(!result?.rowOutput)throw Error('Renderer produced no typed output');}
    catch(error){status=1;result={rowOutput:emptyOutput};this.onError(error);}
    if(this.closed||this.active!==active)return;
    const output=encodeLibraryOutputs({...result,id,status,elapsedMs:performance.now()-start});
    this.onProgress({stage:'returning',id,bytes:output.length});await this.sendTyped(8,id,output);
    if(this.closed||this.active!==active)return;
    active.submitted=true;this.sendContract(3,active.loan,BigInt(status));this.onProgress({stage:'settling',id});
  }
}
